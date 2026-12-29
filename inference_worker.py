"""Run model inference in a separate process from the Gradio server."""

import contextlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from PIL import Image

from analysis_core import Dashboard, prepare_image


class WorkerStopped(RuntimeError):
    """The inference process ended without completing the request."""


def write_worker_event(directory, event, data):
    if event == 'result':
        name = f"{data['id']}-boxes.png"
        data['boxes'].save(directory / name, compress_level=1)
        return dict(data, boxes=name)
    if event == 'heatmap':
        key, heat, overlay, peak = data
        heat_name, overlay_name = f'{key}-heat.png', f'{key}-overlay.png'
        heat.save(directory / heat_name, compress_level=1)
        overlay.save(directory / overlay_name, compress_level=1)
        return key, heat_name, overlay_name, peak
    return data


def read_worker_event(directory, event, data):
    def image(name):
        with Image.open(directory / name) as source:
            return source.copy()

    if event == 'result':
        return dict(data, boxes=image(data['boxes']))
    if event == 'heatmap':
        key, heat, overlay, peak = data
        return key, image(heat), image(overlay), peak
    return data


def worker(request_file):
    directory = request_file.parent
    request = json.loads(request_file.read_text(encoding='utf-8'))
    protocol = sys.stdout

    def send(event, data=None):
        print(json.dumps([event, data], ensure_ascii=False), file=protocol, flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        dashboard = Dashboard(Path(request['data']), request['device'])
        dashboard.catalog = request['catalog']
        dashboard.weights = Path(request['weights'])
        try:
            with Image.open(directory / 'input.png') as image:
                for event, data in dashboard.analyse(image, request['models'],
                                                     request['confidence'], request['size']):
                    send(event, write_worker_event(directory, event, data))
        except ValueError as exc:
            send('invalid', str(exc))
        else:
            send('complete')


def run_attempt(directory, request, log_path):
    request_file = directory / 'request.json'
    request_file.write_text(json.dumps(request), encoding='utf-8')
    command = [sys.executable, '-u', '-X', 'faulthandler', str(Path(__file__).resolve()),
               str(request_file)]
    environment = dict(os.environ, PYTHONIOENCODING='utf-8')
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    completed = False
    with log_path.open('ab') as diagnostic:
        timestamp = datetime.now().astimezone().isoformat(timespec='seconds')
        diagnostic.write(f'\n[{timestamp}] Analysis using {request["device"]}\n'.encode())
        diagnostic.flush()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=diagnostic, env=environment,
                              creationflags=flags, text=True, encoding='utf-8', errors='replace') as process:
            try:
                for line in process.stdout:
                    event, data = json.loads(line)
                    if event == 'invalid':
                        raise ValueError(data)
                    if (event == 'model_error' and request['device'] == 'auto'
                            and 'cuda out of memory' in data[1].lower()):
                        diagnostic.write(f'{data[0]}: {data[1]}\n'.encode('utf-8'))
                        raise WorkerStopped('CUDA ran out of memory.')
                    if event == 'complete':
                        completed = True
                    else:
                        yield event, read_worker_event(directory, event, data)
            except (json.JSONDecodeError, OSError) as exc:
                diagnostic.write(f'Error reading inference output: {exc}\n'.encode('utf-8'))
                raise WorkerStopped('The inference process could not return its results.') from exc
            finally:
                if not completed and process.poll() is None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.terminate()
            status = process.wait()
        if status or not completed:
            detail = f'0x{status & 0xFFFFFFFF:08X}' if status else str(status)
            diagnostic.write(f'Inference worker exited with status {detail}.\n'.encode())
            raise WorkerStopped(f'The inference process stopped (exit {detail}).')


def isolated_analyse(registry, photo, selection, confidence, size):
    image = prepare_image(photo)
    log_path = registry.data / 'analysis.log'
    with tempfile.TemporaryDirectory(prefix='crowd-analysis-') as folder:
        directory = Path(folder)
        image.save(directory / 'input.png', compress_level=1)
        request = dict(data=str(registry.data), weights=str(registry.weights),
                       catalog=registry.public_catalog(), models=selection,
                       confidence=confidence, size=size, device=registry.detector.preferred_device)
        try:
            yield from run_attempt(directory, request, log_path)
        except WorkerStopped as exc:
            if request['device'] == 'cpu':
                raise
            yield 'retry', f'{exc} Retrying on CPU…'
            yield from run_attempt(directory, dict(request, device='cpu'), log_path)


if __name__ == '__main__':
    worker(Path(sys.argv[1]))
