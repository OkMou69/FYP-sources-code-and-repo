"""Local image analysis and checkpoint manager for the Crowd Safety dashboard."""

import json
import math
import os
import secrets
import shutil
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from density import density_field, local_density, render_density

os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

MODEL_LIMIT = 512 * 1024 ** 2
IMAGE_PIXELS = 24_000_000
ARCHITECTURES = ('YOLOv8m', 'Full Swin–YOLO', 'Reduced Swin–YOLO', 'Other detector')
STAGES = ('Original', 'Fine-tuned')


def optional_number(data, key, lower, upper, integer=False):
    value = data.get(key)
    if value is None or value == '':
        return None
    label = {'lr': 'Learning rate', 'batch': 'Batch size', 'imgsz': 'Image size',
             'p33': 'P33', 'p66': 'P66'}[key]
    try:
        number = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{label} must be a number.') from None
    if not lower <= number <= upper or (integer and not number.is_integer()):
        raise ValueError(f'{label} must be between {lower:g} and {upper:g}.')
    return int(number) if integer else number


def model_fields(data):
    name = str(data.get('name', '')).strip()
    if not 1 <= len(name) <= 80:
        raise ValueError('Enter a model name of up to 80 characters.')
    if data.get('architecture') not in ARCHITECTURES or data.get('stage') not in STAGES:
        raise ValueError('Choose an architecture and training stage.')
    return dict(name=name, architecture=data['architecture'], stage=data['stage'],
                lr=optional_number(data, 'lr', 1e-12, 10),
                batch=optional_number(data, 'batch', 1, 65536, integer=True),
                imgsz=optional_number(data, 'imgsz', 32, 8192, integer=True))


def crowd_level(count, thresholds):
    low, high = thresholds['p33'], thresholds['p66']
    if low is None:
        return None
    if count <= low:
        return 'Low'
    return 'Medium' if count <= high else 'High'


def prepare_image(image):
    if not isinstance(image, Image.Image):
        raise ValueError('Upload a valid crowd photo first.')
    if image.width * image.height > IMAGE_PIXELS:
        raise ValueError('Use an image at or below 24 megapixels.')
    return ImageOps.exif_transpose(image).convert('RGB')


def draw_boxes(image, detections):
    scale = min(1, 1280 / max(image.size))
    annotated = image.resize(tuple(max(1, round(size * scale)) for size in image.size),
                             Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default(size=max(10, round(max(annotated.size) / 95)))
    for box, score in detections:
        left, top, right, bottom = [round(value * scale) for value in box]
        draw.rectangle((left, top, right, bottom), outline='#48eea1', width=1)
        label = f'{score:.0%}'
        label_width = round(draw.textlength(label, font=font)) + 7
        label_height = (font.getbbox(label)[3] or 12) + 5
        label_top = max(0, top - label_height)
        draw.rectangle((left, label_top, left + label_width, label_top + label_height), fill='#12382a')
        draw.text((left + 3, label_top + 1), label, font=font, fill='white')
    return annotated


class Detector:
    """Keep one model resident so sequential comparisons fit laptop GPUs."""

    def __init__(self, device):
        self.preferred_device = device
        self.model = None
        self.key = None
        self.warmed = set()

    @staticmethod
    def load(path):
        # Checkpoint deserialization is restricted to the locally authenticated admin.
        import fyp_swin
        from ultralytics import YOLO

        fyp_swin.register_modules()
        model = YOLO(str(path))
        if model.task != 'detect':
            raise ValueError('Choose a detection checkpoint with a person class.')
        names = model.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        person_classes = [int(i) for i, name in names.items()
                          if str(name).strip().lower() in ('person', 'people', 'human', 'pedestrian')]
        if not person_classes:
            raise ValueError('No person class was found in this checkpoint.')
        return model, person_classes

    def clear(self):
        if self.model is not None:
            import torch

            self.model = self.key = None
            self.warmed.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def predict(self, path, image, confidence, size):
        import torch

        if self.key != path:
            self.clear()
            self.model, self.person_classes = self.load(path)
            self.key = path
        device = 'cuda:0' if self.preferred_device == 'auto' and torch.cuda.is_available() else 'cpu'

        def infer(source):
            return self.model.predict(source=source, imgsz=size, conf=confidence, iou=.70,
                                      max_det=2000, classes=self.person_classes, device=device,
                                      verbose=False)[0]

        shape = (size, image.width, image.height, device)
        if shape not in self.warmed:
            infer(image)
            self.warmed.clear()
            self.warmed.add(shape)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = infer(image)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        detections = []
        if result.boxes is not None:
            detections = [(box, score) for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
                          if all(math.isfinite(value) for value in [*box, score])]
        return detections, round(elapsed, 1), device


class Dashboard:
    def __init__(self, data, device):
        self.data = data
        self.data.mkdir(parents=True, exist_ok=True)
        self.weights = self.data / 'checkpoints'
        self.weights.mkdir(exist_ok=True)
        self.catalog_path = self.data / 'catalog.json'
        self.catalog = (json.loads(self.catalog_path.read_text(encoding='utf-8'))
                        if self.catalog_path.exists() else
                        dict(models=[], thresholds=dict(p33=None, p66=None)))
        self.lock = threading.RLock()
        self.detector = Detector(device)
        self.admin_code = f'{secrets.randbelow(10 ** 8):08d}'
        self.sample = None
        from importlib.util import find_spec

        spec = find_spec('ultralytics')
        if spec and spec.origin:
            candidate = Path(spec.origin).parent / 'assets' / 'bus.jpg'
            if candidate.is_file():
                self.sample = candidate

    def write_catalog(self, catalog):
        pending = self.data / 'catalog.pending'
        pending.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding='utf-8')
        os.replace(pending, self.catalog_path)
        self.catalog = catalog

    def public_catalog(self):
        with self.lock:
            return dict(sample=bool(self.sample), thresholds=self.catalog['thresholds'],
                        models=[dict(m, available=(self.weights / m['file']).is_file())
                                for m in self.catalog['models']])

    def update_thresholds(self, data):
        low = optional_number(data, 'p33', 0, 1000000)
        high = optional_number(data, 'p66', 0, 1000000)
        if (low is None) != (high is None) or (low is not None and low >= high):
            raise ValueError('Enter both cutoffs with P33 below P66, or leave both blank.')
        with self.lock:
            self.write_catalog(dict(self.catalog, thresholds=dict(p33=low, p66=high)))
        return self.public_catalog()

    def save_model(self, fields, filename, incoming=None):
        label = model_fields(fields)
        old_id = fields.get('id')
        with self.lock:
            old = next((model for model in self.catalog['models'] if model['id'] == old_id), None)
            if old_id and old is None:
                raise ValueError('Refresh the list and select the model again.')
            if incoming is None and old is None:
                raise ValueError('Choose a .pt checkpoint.')
            if incoming is not None and Path(filename).suffix.lower() != '.pt':
                raise ValueError('Choose a .pt checkpoint.')
            model_id = old_id or secrets.token_hex(10)
            new_file = self.weights / f'{secrets.token_hex(16)}.pt' if incoming is not None else None
            try:
                if new_file:
                    os.replace(incoming, new_file)
                    self.detector.clear()
                    try:
                        model, _ = self.detector.load(new_file)
                    except Exception as exc:
                        detail = str(exc).split('\n')[0][:250]
                        raise ValueError(f'Unable to load this checkpoint. {detail}') from exc
                    del model
                entry = dict(label, id=model_id, file=new_file.name if new_file else old['file'],
                             filename=Path(filename.replace('\\', '/')).name if new_file else old['filename'])
                models = [entry if item['id'] == model_id else item for item in self.catalog['models']]
                if old is None:
                    models.append(entry)
                self.write_catalog(dict(self.catalog, models=models))
            except Exception:
                if new_file:
                    new_file.unlink(missing_ok=True)
                raise
            if new_file and old:
                try:
                    (self.weights / old['file']).unlink(missing_ok=True)
                except OSError:
                    pass
        return self.public_catalog()

    def import_model(self, fields, upload=None):
        if upload is None:
            return self.save_model(fields, '')
        source = Path(upload)
        if source.suffix.lower() != '.pt':
            raise ValueError('Choose a .pt checkpoint.')
        if not 0 < source.stat().st_size <= MODEL_LIMIT:
            raise ValueError('Choose a non-empty .pt file up to 512 MB.')
        incoming = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.weights, prefix='.upload-', delete=False) as stream:
                incoming = Path(stream.name)
                with source.open('rb') as handle:
                    shutil.copyfileobj(handle, stream, length=1024 * 1024)
            return self.save_model(fields, source.name, incoming)
        finally:
            if incoming:
                incoming.unlink(missing_ok=True)

    def delete_model(self, model_id):
        with self.lock:
            previous = self.catalog
            record = next((model for model in previous['models'] if model['id'] == model_id), None)
            if record is None:
                raise ValueError('This model is no longer in the catalog.')
            filename = Path(record['file'])
            if filename.name != record['file'] or filename.suffix.lower() != '.pt':
                raise ValueError('This model has an invalid checkpoint filename.')
            checkpoint = self.weights / filename
            if self.detector.key == checkpoint:
                self.detector.clear()
            remaining = [model for model in previous['models'] if model['id'] != model_id]
            self.write_catalog(dict(previous, models=remaining))
            try:
                checkpoint.unlink(missing_ok=True)
            except OSError:
                self.write_catalog(previous)
                raise
            return self.public_catalog()

    def analyse(self, uploaded_image, model_ids, confidence, size):
        """Yield the detection results before generating shared-scale heatmaps."""
        if not isinstance(model_ids, list) or not model_ids or len(model_ids) > 12:
            raise ValueError('Select between one and twelve models.')
        if not all(isinstance(model_id, str) for model_id in model_ids):
            raise ValueError('Choose models from the model list.')
        try:
            confidence = float(confidence)
            size = int(size)
        except (ValueError, TypeError):
            raise ValueError('Check the inference settings.') from None
        if not .01 <= confidence <= .99 or size not in (480, 640, 960, 1280):
            raise ValueError('Check the inference confidence and image size.')
        image = prepare_image(uploaded_image)
        with self.lock:
            catalog = {m['id']: m for m in self.catalog['models']}
            if any(model_id not in catalog for model_id in model_ids):
                raise ValueError('Refresh the list and select your models again.')
            thresholds = self.catalog['thresholds']
        yield 'settings', dict(thresholds=thresholds, width=image.width, height=image.height,
                               confidence=confidence, size=size, iou=.70)
        fields_by_model = {}
        for model_id in dict.fromkeys(model_ids):
            model = catalog[model_id]
            yield 'running', model['name']
            try:
                with self.lock:
                    path = self.weights / model['file']
                    if not path.is_file():
                        raise ValueError('Checkpoint file missing. Replace it in Manage models.')
                    detections, elapsed, device = self.detector.predict(path, image, confidence, size)
                boxes = draw_boxes(image, detections)
            except Exception as exc:
                yield 'model_error', (model['name'], str(exc).split('\n')[0][:280])
                continue
            count = len(detections)
            yield 'result', dict(id=model_id, model=model, boxes=boxes, count=count,
                                 level=crowd_level(count, thresholds), elapsed_ms=elapsed,
                                 device=device, confidence_mean=sum(score for _, score in detections) / count if count else None,
                                 capped=count >= 2000)
            fields_by_model[model_id] = [{'xyxy': box} for box, _ in detections]
        if fields_by_model:
            yield 'heatmaps', None
            grids = {key: density_field(image.size, detections) for key, detections in fields_by_model.items()}
            shared_max = max(float(local_density(grid).max()) for grid in grids.values())
            for model_id, grid in grids.items():
                try:
                    heat, overlay = render_density(image, grid, shared_max)
                    yield 'heatmap', (model_id, heat, overlay, shared_max)
                except (ValueError, OSError, MemoryError) as exc:
                    yield 'heatmap_error', (catalog[model_id]['name'], f'Could not generate a density heatmap. {exc}')
