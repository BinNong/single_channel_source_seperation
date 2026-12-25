"""Package and independently rebuild the IEEE Access submission."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = ROOT / 'paper5'
OUT = PAPER / 'access_submission'
WORK = ROOT / '.workbuddy'
TEMPLATE_URL = ('https://ieeeaccess.ieee.org/wp-content/uploads/2026/05/'
                'ACCESS_latex_template_20260513-1-1.zip')
TITLE = ('When Waveform Gains Do Not Reach Bits in Single-Channel '
         'Co-Frequency Separation: An Oracle-Controlled Diagnosis')


def run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env['PATH'] = '/Library/TeX/texbin:' + env['PATH']
    return subprocess.run(args, cwd=cwd, env=env, check=True,
                          capture_output=True, text=True)


def pdf_text(path: Path) -> str:
    return run('pdftotext', '-layout', str(path), '-').stdout


def pdf_pages(path: Path) -> int:
    info = run('pdfinfo', str(path)).stdout
    return int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))


def expected_flat() -> str:
    lines = []
    for line in (PAPER / 'main.tex').read_text().splitlines(keepends=True):
        marker = line.strip()
        if marker.startswith('\\input{tables/') and marker.endswith('}'):
            name = marker[len('\\input{tables/'):-1]
            lines.append((PAPER / 'tables' / f'{name}.tex').read_text())
        else:
            lines.append(line)
    return ''.join(lines)


def check_portal_metadata() -> int:
    main = (PAPER / 'main.tex').read_text()
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', main,
                         re.S).group(1)
    abstract = abstract.replace('\\,', ' ').replace('$', '').replace('--', '–')
    abstract = re.sub(r'(?<![\w])-(?=\d)', '−', abstract)
    abstract = re.sub(r'[{}]', '', abstract)
    abstract = ' '.join(abstract.split())
    portal = ' '.join((PAPER / 'abstract.txt').read_text().split())
    assert abstract == portal, 'abstract.txt does not match main.tex'
    words = len(portal.split())
    assert 150 <= words <= 250, f'Abstract has {words} words'
    keywords = re.search(r'\\begin\{keywords\}(.*?)\\end\{keywords\}', main,
                         re.S).group(1)
    keywords = ' '.join(keywords.replace('\n', ' ').split()).rstrip('.')
    expected = [x.strip() for x in keywords.split(',')]
    portal_keywords = [x.strip() for x in
                       (PAPER / 'keywords.txt').read_text().split(';')]
    assert expected == portal_keywords, 'keywords.txt does not match main.tex'
    assert 3 <= len(expected) <= 10
    assert main.count('\\begin{IEEEbiographynophoto}') == 3
    assert '\\documentclass{ieeeaccess}' in main
    return words


def file_record(path: Path) -> dict:
    return {'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    WORK.mkdir(exist_ok=True)
    for name in ('main.pdf', 'main_flat.pdf', 'main_flat.tex',
                 'cover_letter.pdf'):
        assert (PAPER / name).is_file(), f'Build required: paper5/{name}'
    assert (PAPER / 'main_flat.tex').read_text() == expected_flat(), \
        'main_flat.tex is stale; run make_tables.py'
    abstract_words = check_portal_metadata()
    text = pdf_text(PAPER / 'main.pdf')
    assert text == pdf_text(PAPER / 'main_flat.pdf'), \
        'main.pdf and main_flat.pdf differ'
    assert '??' not in text and '[?]' not in text, 'Unresolved PDF reference'
    pages = pdf_pages(PAPER / 'main.pdf')
    assert pages == pdf_pages(PAPER / 'main_flat.pdf')
    assert pages <= 20
    assert '\\input{tables/' not in (PAPER / 'main_flat.tex').read_text()

    OUT.mkdir(exist_ok=True)
    source_files = [
        'ieeeaccess.cls', 'IEEEtran.cls', 'IEEEtran.bst', 'spotcolor.sty',
        'bullet.png', 'logo.png', 'notaglinelogo.png',
    ]
    for pattern in ('*.pfb', '*.tfm', '*.fd', '*.map'):
        source_files.extend(path.name for path in PAPER.glob(pattern))
    figure_paths = sorted(set(re.findall(
        r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',
        (PAPER / 'main_flat.tex').read_text())))
    assert len(figure_paths) == 10
    for name in source_files + figure_paths:
        assert (PAPER / name).is_file(), f'Missing source dependency: {name}'
    vendor = PAPER / 'access_template' / 'ACCESS_latex_template_20260513'
    for name in source_files:
        assert (PAPER / name).read_bytes() == (vendor / name).read_bytes(), \
            f'Vendored template file changed: {name}'

    with tempfile.TemporaryDirectory(prefix='access_source_', dir=WORK) as tmp:
        source = Path(tmp)
        shutil.copyfile(PAPER / 'main_flat.tex', source / 'main.tex')
        for name in source_files + figure_paths:
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PAPER / name, target)
        result = run('pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                     'main.tex', cwd=source)
        (WORK / 'access_source_build.log').write_text(result.stdout)
        result = run('pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                     'main.tex', cwd=source)
        (WORK / 'access_source_build.log').write_text(result.stdout)
        assert 'undefined references' not in result.stdout
        assert not re.search(r'Citation .* undefined', result.stdout)
        assert pdf_text(source / 'main.pdf') == text, \
            'Independently rebuilt source PDF differs from main.pdf'
        assert pdf_pages(source / 'main.pdf') == pages
        for path in source.rglob('._*'):
            path.unlink()
        with ZipFile(OUT / 'IEEE_Access_source.zip', 'w', ZIP_DEFLATED) as zf:
            for path in sorted(source.rglob('*')):
                if path.is_file() and path.name != 'main.pdf' and path.suffix in {
                    '.tex', '.cls', '.sty', '.bst', '.png', '.pdf',
                    '.pfb', '.tfm', '.fd', '.map',
                }:
                    zf.write(path, path.relative_to(source).as_posix())

    shutil.copyfile(PAPER / 'main.pdf', OUT / 'IEEE_Access_main.pdf')
    shutil.copyfile(PAPER / 'cover_letter.pdf', OUT / 'cover_letter.pdf')
    for name in ('abstract.txt', 'keywords.txt'):
        shutil.copyfile(PAPER / name, OUT / name)
    with ZipFile(OUT / 'IEEE_Access_source.zip') as zf:
        assert zf.testzip() is None
        zip_files = zf.namelist()
        assert 'main.tex' in zip_files and 'ieeeaccess.cls' in zip_files
        assert len([x for x in zip_files if x.endswith('.pdf')]) == 10
        assert not any(x.startswith('._') or '/._' in x for x in zip_files)
        assert not any('access_template' in x for x in zip_files)
    manifest = {
        'venue': 'IEEE Access',
        'manuscript_type': 'Research Article',
        'title': TITLE,
        'authors': ['Bin Nong', 'Weihong Fu', 'Zhuoyun Jiang'],
        'corresponding_author': 'Bin Nong',
        'corresponding_email': 'nongbin@tfswufe.edu.cn',
        'abstract_words': abstract_words,
        'pages': pages,
        'template': TEMPLATE_URL,
        'upload': {
            'manuscript_pdf': 'IEEE_Access_main.pdf',
            'editable_latex': 'IEEE_Access_source.zip (root file: main.tex)',
            'cover_letter': 'cover_letter.pdf',
        },
        'verified': [
            'main.tex and main_flat.tex match after table expansion',
            'Main and flat PDF text match exactly',
            'Source ZIP was independently recompiled twice with pdflatex',
            'Independently rebuilt PDF text matches the submitted PDF',
            'No undefined citations or references in final builds',
            'Three author biographies follow the references',
            'Abstract and keyword metadata match the manuscript',
            'All source files and manuscript PDF are below 40 MB',
        ],
        'author_actions_before_submission': [
            'Publish the updated repository, including paper5_task_oriented/README.md',
            'Verify all author details and approvals',
            'Check public-repository disclosure against the companion double-blind review',
            'Associate a public, populated ORCID profile with the submitting author',
            'Complete the submission-system declarations and final upload review',
        ],
        'files': {path.name: file_record(path)
                  for path in sorted(OUT.iterdir()) if path.is_file()
                  and path.name != 'manifest.json'},
    }
    for name, record in manifest['files'].items():
        assert record['bytes'] <= 40_000_000, f'File exceeds 40 MB: {name}'
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'PASS: {OUT}')
    print(f'{pages} pages; abstract {abstract_words} words; '
          f'{len(zip_files)} source files; independent rebuild matches.')


if __name__ == '__main__':
    main()
