"""Gradio interface for local crowd detection and checkpoint management."""

import argparse
import hmac
import logging
import os
from html import escape
from pathlib import Path

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

import gradio as gr
from PIL import Image

from analysis_core import ARCHITECTURES, STAGES, Dashboard
from inference_worker import WorkerStopped, isolated_analyse

ROOT = Path(__file__).resolve().parent
NEW = '__new__'
MODEL_QUEUE = dict(concurrency_id='checkpoint_operations', concurrency_limit=1)
PRIVATE = dict(api_visibility='private')
BASIC_HEADERS = ['Model', 'Stage', 'People', 'Crowd level']
DETAIL_HEADERS = ['Model', 'Stage', 'People', 'Crowd level', 'Count change',
                  'Inference (ms)', 'Mean confidence', 'Learning rate', 'Batch', 'Training size']
CSS = """
.gradio-container { max-width: 1280px !important; }
#page-title { padding: 8px 0 5px; }
#page-title h1 { font-size: clamp(2.2rem, 5vw, 3.25rem); line-height: 1.12; }
#run-button { font-weight: 650; }
#result-summary .metrics { display: grid; grid-template-columns: .7fr 1fr 1.4fr; gap: 12px;
  border: 1px solid var(--border-color-primary); border-radius: 6px; padding: 11px 14px; }
#result-summary small { display: block; margin-bottom: 2px; color: var(--body-text-color-subdued); }
#result-summary strong { overflow-wrap: anywhere; font-size: 1.07rem; }
#result-summary .number { font-size: 1.5rem; line-height: 1.25; }
@media (max-width: 620px) {
  #result-summary .metrics { padding: 8px; gap: 6px; }
}
"""


def catalog_options(catalog, selection):
    choices = [(f"{model['name']} · {model['stage']}", model['id'])
               for model in catalog['models'] if model['available']]
    valid = {model_id for _, model_id in choices}
    selected = [model_id for model_id in (selection or []) if model_id in valid]
    if not selected and choices:
        selected = [choices[0][1]]
    return choices, selected


def editor_options(catalog):
    return [('Add a model', NEW)] + [(model['name'] + ' · ' + model['stage'], model['id'])
                                     for model in catalog['models']]


def saved_rows(catalog):
    return [[model['name'], model['architecture'], model['stage'], model['filename'],
             'Ready' if model['available'] else 'File missing'] for model in catalog['models']]


def initial_result():
    return dict(models={}, settings={}, errors=[])


def comparison_rows(models):
    basic, detailed = [], []
    counts = [result['count'] for result in models.values()]
    for result in models.values():
        model = result['model']
        count = result['count']
        summary = [model['name'], model['stage'], str(count) + ('+' if result['capped'] else ''),
                   result['level'] or 'Cutoffs needed']
        basic.append(summary)
        change = count - counts[0]
        confidence = result['confidence_mean']
        detailed.append(summary + [
            'Reference' if len(basic) == 1 else f'{change:+d}',
            str(result['elapsed_ms']), '—' if confidence is None else f'{confidence:.1%}',
            '—' if model['lr'] is None else f"{model['lr']:g}",
            '—' if model['batch'] is None else str(model['batch']),
            '—' if model['imgsz'] is None else f"{model['imgsz']} px",
        ])
    return basic, detailed


def render_results(state, selected, view, heat_style):
    models = state['models']
    if selected not in models:
        selected = next(iter(models), None)
    result = models.get(selected)
    basic, detailed = comparison_rows(models)
    note = []
    if len(models) > 1:
        counts = [record['count'] for record in models.values()]
        if min(counts) == max(counts):
            note.append('The selected models returned the same count.')
        else:
            note.append(f'Estimated counts range from **{min(counts)} to {max(counts)} people** on this image.')
    if result:
        thresholds = state['settings']['thresholds']
        if thresholds['p33'] is None:
            note.append('Enter P33 and P66 in Manage Models to label crowd levels.')
        if view == 'Detailed':
            settings = state['settings']
            device = 'CUDA GPU' if result['device'].startswith('cuda') else 'CPU'
            note.append(f"Inference: {settings['size']} px · confidence {settings['confidence']:g} · {device}. "
                        'Count change uses the first completed model as the reference.')
            note.append('Inference time excludes loading and warm-up. Training size records how each checkpoint was trained.')
    for name, message in state['errors']:
        safe = escape(f'{name}: {message}').replace('|', r'\|')
        note.append(f'**{safe}**')
    if result:
        level = result['level'] or 'Cutoffs needed'
        name = escape(result['model']['name'])
        count = str(result['count']) + ('+' if result['capped'] else '')
        summary = (f'<div class="metrics"><div><small>People detected</small><strong class="number">{count}</strong></div>'
                   f'<div><small>Estimated crowd level</small><strong>{level}</strong></div>'
                   f'<div><small>Selected model</small><strong>{name}</strong></div></div>')
    else:
        summary = ''
    heat = None
    if result:
        heat = result.get('overlay' if heat_style == 'Overlay' else 'heatmap')
    return (
        summary,
        result['boxes'] if result else None,
        heat,
        gr.update(value=basic or None, visible=view == 'Overview' and len(models) > 1),
        gr.update(value=detailed or None, visible=view == 'Detailed' and bool(models)),
        '\n\n'.join(note),
    )


def create_app(registry):
    catalog = registry.public_catalog()
    initial_choices, initial_selection = catalog_options(catalog, [])
    with gr.Blocks(title='Crowd Safety Dashboard', delete_cache=(900, 3600)) as app:
        result_state = gr.State(initial_result())
        admin_state = gr.State(False)
        pending_delete = gr.State(None)
        gr.Markdown('# Crowd Safety Dashboard\nCompare person detections on the same image.',
                    elem_id='page-title')
        with gr.Tabs():
            with gr.Tab('Analyse Image'):
                with gr.Row():
                    with gr.Column(scale=1, min_width=270):
                        image = gr.Image(label='Crowd image', sources=['upload'], type='pil',
                                         image_mode='RGB', height=215)
                        if registry.sample:
                            sample = gr.Button('Try sample image', size='sm')
                        models = gr.CheckboxGroup(label='Models to run', choices=initial_choices,
                                                 value=initial_selection)
                        no_models = gr.Markdown('Add a checkpoint in **Manage Models**.',
                                                visible=not initial_choices)
                        refresh = gr.Button('Refresh model list', size='sm')
                        with gr.Accordion('Inference settings', open=False):
                            confidence = gr.Slider(.01, .99, .33, step=.01, label='Confidence threshold')
                            size = gr.Dropdown([480, 640, 960, 1280], value=640, label='Inference image size')
                            gr.Markdown('All selected models use these settings.')
                        run = gr.Button('Analyse image', variant='primary', elem_id='run-button')
                        status = gr.Markdown()
                    with gr.Column(scale=3, min_width=430):
                        with gr.Row():
                            shown = gr.Dropdown(choices=[], value=None, label='Result to view')
                            mode = gr.Radio(['Overview', 'Detailed'], value='Overview', label='Result details')
                        summary = gr.HTML(elem_id='result-summary')
                        with gr.Tabs():
                            with gr.Tab('Bounding boxes'):
                                box_view = gr.Image(label='Person detections', interactive=False, height=385,
                                                    format='png')
                            with gr.Tab('Density heatmap'):
                                heat_style = gr.Radio(['Overlay', 'Heatmap only'], value='Overlay',
                                                      label='Heatmap display')
                                heat_view = gr.Image(label='Estimated density', interactive=False, height=385,
                                                     format='png')
                                gr.Markdown('Warmer colours show more detections in that part of the image. '
                                            'Models share a colour scale within one analysis.')
                        basic_table = gr.Dataframe(headers=BASIC_HEADERS, interactive=False,
                                                  visible=False, label='Model comparison')
                        detail_table = gr.Dataframe(headers=DETAIL_HEADERS, interactive=False,
                                                   visible=False, label='Model comparison')
                        notes = gr.Markdown()
            with gr.Tab('Manage Models'):
                with gr.Column() as locked:
                    gr.Markdown('### Admin access\nEnter the code shown in the launcher or VS Code terminal.')
                    code = gr.Textbox(label='Admin code', type='password', max_lines=1)
                    unlock = gr.Button('Unlock', variant='primary')
                    login_note = gr.Markdown()
                with gr.Column(visible=False) as panel:
                    with gr.Row():
                        with gr.Column(scale=1):
                            saved = gr.Dataframe(headers=['Model', 'Architecture', 'Stage', 'File', 'Status'],
                                                 value=saved_rows(catalog) or None, interactive=False,
                                                 label='Saved checkpoints')
                            gr.Markdown('### Crowd density cutoffs\nUse the person-count percentiles from your reference dataset.')
                            with gr.Row():
                                p33 = gr.Number(label='P33', value=catalog['thresholds']['p33'], minimum=0)
                                p66 = gr.Number(label='P66', value=catalog['thresholds']['p66'], minimum=0)
                            save_thresholds = gr.Button('Save cutoffs')
                            threshold_note = gr.Markdown()
                        with gr.Column(scale=1):
                            gr.Markdown('### Checkpoint details')
                            edit_choice = gr.Dropdown(editor_options(catalog), value=NEW, label='Action')
                            name = gr.Textbox(label='Display name', max_lines=1)
                            with gr.Row():
                                architecture = gr.Dropdown(list(ARCHITECTURES), value=ARCHITECTURES[0],
                                                           label='Architecture')
                                stage = gr.Radio(list(STAGES), value=STAGES[0], label='Training stage')
                            upload = gr.File(label='Checkpoint file', file_types=['.pt'],
                                             type='filepath', file_count='single')
                            model_file_note = gr.Markdown('Use a trusted Ultralytics detection checkpoint.')
                            gr.Markdown('### Training settings (optional)')
                            with gr.Row():
                                lr = gr.Number(label='Learning rate', value=None)
                                batch = gr.Number(label='Batch size', value=None, precision=0, minimum=1)
                                imgsz = gr.Number(label='Training image size', value=None, precision=0, minimum=32)
                            with gr.Row():
                                save_model = gr.Button('Save model', variant='primary')
                                delete_request = gr.Button('Delete model', variant='stop', visible=False)
                            with gr.Group(visible=False) as delete_panel:
                                delete_note = gr.Markdown()
                                with gr.Row():
                                    cancel_delete = gr.Button('Cancel')
                                    confirm_delete = gr.Button('Delete checkpoint', variant='stop')
                            admin_note = gr.Markdown()
                    lock = gr.Button('Lock model manager', size='sm')

        view_outputs = [summary, box_view, heat_view, basic_table, detail_table, notes]
        input_controls = [run, refresh, models, image, confidence, size, mode, heat_style]
        if registry.sample:
            input_controls.append(sample)

        def result_updates(state, message, selected_mode, selected_heat, active):
            items = [(f"{r['model']['name']} · {r['model']['stage']}", key)
                     for key, r in state['models'].items()]
            focused = items[0][1] if items else None
            return (state, message, gr.update(choices=items, value=focused, interactive=not active),
                    *render_results(state, focused, selected_mode, selected_heat),
                    *(gr.update(interactive=not active) for _ in input_controls))

        def analyse(photo, selection, minimum, inference_size, selected_mode, selected_heat):
            state = initial_result()
            yield result_updates(state, 'Starting analysis…', selected_mode, selected_heat, True)
            message = ''
            try:
                for kind, data in isolated_analyse(registry, photo, selection, minimum, inference_size):
                    if kind == 'settings':
                        state = dict(state, settings=data)
                        continue
                    if kind == 'retry':
                        state = initial_result()
                        message = data
                    if kind == 'running':
                        message = f'Running **{escape(data)}**…'
                    if kind == 'result':
                        state = dict(state, models=dict(state['models'], **{data['id']: data}))
                        message = f"{len(state['models'])} model result(s) ready."
                    if kind in ('model_error', 'heatmap_error'):
                        state = dict(state, errors=[*state['errors'], data])
                    if kind == 'heatmaps':
                        message = 'Generating density heatmaps…'
                    if kind == 'heatmap':
                        model_id, heat, overlay, _ = data
                        result = dict(state['models'][model_id], heatmap=heat, overlay=overlay)
                        state = dict(state, models=dict(state['models'], **{model_id: result}))
                    yield result_updates(state, message, selected_mode, selected_heat, True)
                count = len(state['models'])
                message = f'{count} of {len(selection)} models completed.' if count else 'No models completed. Check the errors below the results.'
            except ValueError as exc:
                message = str(exc)
            except WorkerStopped as exc:
                message = f'{exc} The dashboard is still running. See data/analysis.log for details.'
            except Exception:
                logging.exception('Analysis failed')
                message = 'Analysis stopped. See the terminal for details.'
            yield result_updates(state, message, selected_mode, selected_heat, False)

        run.click(analyse, [image, models, confidence, size, mode, heat_style],
                  [result_state, status, shown, *view_outputs, *input_controls],
                  **MODEL_QUEUE, **PRIVATE,
                  show_progress='hidden')

        def redraw(state, selection, display_mode, density_mode):
            return render_results(state, selection, display_mode, density_mode)

        for control in (shown, mode, heat_style):
            control.input(redraw, [result_state, shown, mode, heat_style], view_outputs, **PRIVATE)

        def reset(selected_mode, selected_heat):
            state = initial_result()
            return state, '', gr.update(value=None, choices=[]), *render_results(state, None, selected_mode, selected_heat)

        reset_outputs = [result_state, status, shown, *view_outputs]
        for control in (image, models, confidence, size):
            control.input(reset, [mode, heat_style], reset_outputs, **PRIVATE)
        if registry.sample:
            def load_sample():
                with Image.open(registry.sample) as source:
                    return source.convert('RGB')

            sample.click(load_sample, outputs=image, **PRIVATE).then(
                reset, [mode, heat_style], reset_outputs, **PRIVATE)

        def refresh_models(selection):
            choices, selected = catalog_options(registry.public_catalog(), selection)
            return gr.update(choices=choices, value=selected), gr.update(visible=not choices)

        refresh.click(refresh_models, models, [models, no_models], **PRIVATE)

        def authenticate(value):
            allowed = hmac.compare_digest((value or '').strip().encode(), registry.admin_code.encode())
            return (allowed, gr.update(visible=not allowed), gr.update(visible=allowed), '',
                    '' if allowed else 'Enter the code shown in the launcher or terminal.')

        auth_outputs = [admin_state, locked, panel, code, login_note]
        for event in (unlock.click, code.submit):
            event(authenticate, code, auth_outputs, **PRIVATE)
        lock.click(lambda: (False, gr.update(visible=True), gr.update(visible=False), '', '',
                            gr.update(visible=False), None),
                   outputs=[*auth_outputs, delete_panel, pending_delete], **PRIVATE)

        def edit_fields(catalog, model_id, note=''):
            record = next((m for m in catalog['models'] if m['id'] == model_id), None)
            if record is None:
                fields = ('', ARCHITECTURES[0], STAGES[0], None, None, None, None,
                          'Use a trusted Ultralytics detection checkpoint.')
            else:
                fields = (record['name'], record['architecture'], record['stage'], None, record['lr'],
                          record['batch'], record['imgsz'],
                          f"Current file: **{escape(record['filename'])}**. Attach a new file to replace it.")
            return (*fields, note, gr.update(visible=record is not None),
                    gr.update(visible=False), None)

        form_fields = [name, architecture, stage, upload, lr, batch, imgsz, model_file_note,
                       admin_note, delete_request, delete_panel, pending_delete]
        catalog_outputs = [saved, edit_choice, *form_fields, models, no_models]

        def catalog_updates(catalog, model_id, selected, note):
            choices, selection = catalog_options(catalog, selected)
            return (saved_rows(catalog) or None, gr.update(choices=editor_options(catalog), value=model_id),
                    *edit_fields(catalog, model_id, note),
                    gr.update(choices=choices, value=selection), gr.update(visible=not choices))

        def load_editor(allowed, model_id):
            if allowed is not True:
                raise gr.Error('Unlock Manage Models first.')
            return edit_fields(registry.public_catalog(), model_id)

        edit_choice.input(load_editor, [admin_state, edit_choice], form_fields, **PRIVATE)

        def persist_model(allowed, model_id, display_name, arch, training_stage,
                          checkpoint, learning_rate, batch_size, training_size, selected):
            if allowed is not True:
                raise gr.Error('Unlock Manage Models first.')
            before = registry.public_catalog()
            fields = dict(id=None if model_id == NEW else model_id, name=display_name,
                          architecture=arch, stage=training_stage, lr=learning_rate,
                          batch=batch_size, imgsz=training_size)
            try:
                current = registry.import_model(fields, checkpoint)
            except (ValueError, OSError) as exc:
                return {admin_note: f'**{escape(str(exc))}**'}
            if model_id == NEW:
                before_ids = {entry['id'] for entry in before['models']}
                model_id = next(entry['id'] for entry in current['models'] if entry['id'] not in before_ids)
            return catalog_updates(current, model_id, selected, 'Model saved. It’s available in **Analyse Image**.')

        save_model.click(persist_model, [admin_state, edit_choice, name, architecture, stage, upload,
                         lr, batch, imgsz, models], catalog_outputs,
                         **MODEL_QUEUE, **PRIVATE)

        def request_deletion(allowed, model_id):
            if allowed is not True:
                raise gr.Error('Unlock Manage Models first.')
            record = next((entry for entry in registry.public_catalog()['models']
                           if entry['id'] == model_id), None)
            if record is None:
                raise gr.Error('Select a saved model to delete.')
            return (gr.update(visible=True),
                    f"Delete **{escape(record['name'])}** and its checkpoint copy from the dashboard?",
                    model_id)

        delete_request.click(request_deletion, [admin_state, edit_choice],
                             [delete_panel, delete_note, pending_delete], **PRIVATE)
        cancel_delete.click(lambda: (gr.update(visible=False), None),
                            outputs=[delete_panel, pending_delete], **PRIVATE)

        def persist_deletion(allowed, confirmed_id, current_id, selected, results, view, density):
            if allowed is not True:
                raise gr.Error('Unlock Manage Models first.')
            if not confirmed_id or confirmed_id != current_id:
                raise gr.Error('Select the model again before confirming deletion.')
            try:
                current = registry.delete_model(confirmed_id)
            except (ValueError, OSError) as exc:
                return {admin_note: f'**{escape(str(exc))}**'}
            changes = dict(zip(catalog_outputs, catalog_updates(current, NEW, selected, 'Model deleted.')))
            if confirmed_id in results['models']:
                changes.update(zip(reset_outputs, reset(view, density)))
            return changes

        confirm_delete.click(persist_deletion,
                             [admin_state, pending_delete, edit_choice, models, result_state, mode, heat_style],
                             [*catalog_outputs, *reset_outputs], **MODEL_QUEUE, **PRIVATE)

        def persist_cutoffs(allowed, low, high):
            if allowed is not True:
                raise gr.Error('Unlock Manage Models first.')
            try:
                registry.update_thresholds(dict(p33=low, p66=high))
            except (ValueError, OSError) as exc:
                return f'**{escape(str(exc))}**'
            return 'Cutoffs saved. Run another analysis to use them.'

        save_thresholds.click(persist_cutoffs, [admin_state, p33, p66], threshold_note,
                              **MODEL_QUEUE, **PRIVATE)
    return app.queue(default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7861)
    parser.add_argument('--device', choices=('auto', 'cpu'), default='auto')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    registry = Dashboard(args.data.resolve(), args.device)
    print(f'\nCrowd Safety Dashboard\nBrowser: http://127.0.0.1:{args.port}\n'
          f'Admin code: {registry.admin_code}\nKeep this terminal open while using the dashboard.\n',
          flush=True)
    create_app(registry).launch(server_name='127.0.0.1', server_port=args.port,
                                share=False, inbrowser=not args.no_browser, max_file_size='512mb',
                                css=CSS, footer_links=[])


if __name__ == '__main__':
    main()
