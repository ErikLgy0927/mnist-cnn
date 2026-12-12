"""Run the full experiment and save a self-contained, executed notebook."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'experiment.py'
NOTEBOOK = ROOT / 'MNIST_CNN.ipynb'
OUTPUT = ROOT / 'outputs'


def make_notebook():
    cells = []
    lines = []
    markdown = False

    def append_cell():
        if markdown:
            text = '\n'.join(line.removeprefix('# ') if line != '#' else '' for line in lines)
            cells.append(nbformat.v4.new_markdown_cell(text.strip()))
        elif any(line.strip() for line in lines):
            cells.append(nbformat.v4.new_code_cell('\n'.join(lines).strip()))

    for line in SOURCE.read_text(encoding='utf-8').splitlines():
        if line in ('# %%', '# %% [markdown]'):
            append_cell()
            markdown = line.endswith('[markdown]')
            lines = []
        else:
            lines.append(line)
    append_cell()
    return nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3 (ipykernel)', 'language': 'python'},
    })


class ConsoleNotebookClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg['msg_type'] == 'stream' and msg['content']['name'] == 'stdout':
            print(msg['content']['text'], end='', flush=True)
        return super().process_message(msg, cell, cell_index)


def main():
    OUTPUT.mkdir(exist_ok=True)
    notebook = make_notebook()
    print('Starting MNIST CNN on CPU. See the console for per-epoch results.', flush=True)
    client = ConsoleNotebookClient(notebook, timeout=3600, kernel_name='python3',
                                   resources={'metadata': {'path': str(ROOT)}})
    try:
        client.execute()
    except Exception:
        nbformat.write(notebook, OUTPUT / 'failed_run.ipynb')
        raise
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    print(f'Notebook saved: {NOTEBOOK}', flush=True)
    html, _ = HTMLExporter(template_name='lab').from_notebook_node(notebook)
    (OUTPUT / 'MNIST_CNN.html').write_text(html, encoding='utf-8')
    print(f'Readable HTML preview: {OUTPUT / "MNIST_CNN.html"}', flush=True)


if __name__ == '__main__':
    main()
