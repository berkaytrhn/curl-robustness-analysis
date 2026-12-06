"""Build the readable PDF supplement using the Codex bundled Python runtime."""
import html
import json
from pathlib import Path
import re
import textwrap

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted

ROOT = Path(__file__).resolve().parents[1]
report = json.loads((ROOT / 'docs/verification.json').read_text(encoding='utf-8'))
assert report['success'], 'Do not generate a successful-execution guide without evidence'
lines = [
    'Verification completed successfully on the local RTX 3060 using PyTorch ' + report['packages']['torch'] +
    ' and bundled CUDA ' + report['cuda_runtime'] + '. The complete three-task verification took ' +
    f"{report['elapsed_seconds']:.1f} seconds, including environment setup, evaluation, videos and checkpoint checks.",
    '', '| Task | Training decisions | Update iterations | Evaluation steps | Run time |',
    '| --- | --- | --- | --- | --- |'
]
for task in report['tasks']:
    lines.append(f"| {task['domain']} {task['task']} | {task['training_steps']} | {task['gradient_updates']} | 0, 64, 128 | {task['elapsed_seconds']:.1f} s |")
lines += ['', 'All three tasks produced nonblank pixel observations, finite actor, critic and CURL losses, changed actor parameters, saved videos, TensorBoard event files and successfully reloaded policies that produced finite actions. The CUDA computation and backward-pass check also passed. Each subprocess returned exit code zero. These checks establish execution and integration, not convergence or benchmark reproduction.', '',
          'The machine-readable record is docs/verification.json. Individual output locations are listed there; each includes args.json, train.log, eval.log, execution_summary.json, model weights, video files and TensorBoard events. The verification uses one seed, the intended batch size of 128 and a deliberately small replay buffer.', '',
          'Exact installed versions: ' + ', '.join(name + ' ' + version for name, version in report['packages'].items()) + '.']
md_path = ROOT / 'docs/proposal_response.md'
source = md_path.read_text(encoding='utf-8')
source = re.sub(r'(## 3 Execution evidence\n\n).*?(\n## 4 How to run the project yourself)',
                lambda m: m.group(1) + '\n'.join(lines) + '\n' + m.group(2),
                source, flags=re.DOTALL)
md_path.write_text(source, encoding='utf-8')

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='GuideTitle', fontName='Helvetica-Bold', fontSize=21, leading=25, textColor=colors.black, spaceAfter=16))
styles.add(ParagraphStyle(name='GuideH1', fontName='Helvetica-Bold', fontSize=14, leading=18, textColor=colors.black, spaceBefore=16, spaceAfter=8, keepWithNext=True))
styles.add(ParagraphStyle(name='GuideH2', fontName='Helvetica-Bold', fontSize=11, leading=14, textColor=colors.black, spaceBefore=11, spaceAfter=6, keepWithNext=True))
styles.add(ParagraphStyle(name='GuideBody', fontName='Helvetica', fontSize=10, leading=14, spaceAfter=8, splitLongWords=True, allowWidows=0, allowOrphans=0))
styles.add(ParagraphStyle(name='GuideCell', fontName='Helvetica', fontSize=8.3, leading=11, spaceAfter=0))
styles.add(ParagraphStyle(name='GuideCode', fontName='Courier', fontSize=8, leading=11, leftIndent=8, rightIndent=6, spaceBefore=4, spaceAfter=10, backColor=colors.HexColor('#f3f4f6')))

def paragraph(text, style='GuideBody'):
    escaped = html.escape(text)
    escaped = re.sub(r'(https?://[^\s]+)', lambda m: '<link href="' + m.group(1).rstrip('.') + '">' + m.group(1) + '</link>', escaped)
    return Paragraph(escaped, styles[style])

story = []
raw = source.splitlines()
i = 0
while i < len(raw):
    line = raw[i]
    if not line.strip():
        i += 1
        continue
    if line.startswith('```'):
        code = []
        i += 1
        while i < len(raw) and not raw[i].startswith('```'):
            parts = textwrap.wrap(raw[i], width=94, subsequent_indent='  ', break_long_words=False, break_on_hyphens=False) or ['']
            code.extend(part + (' `' if j < len(parts)-1 else '') for j, part in enumerate(parts))
            i += 1
        story.append(Preformatted('\n'.join(code), styles['GuideCode']))
    elif line.startswith('|'):
        rows = []
        while i < len(raw) and raw[i].startswith('|'):
            cells = [v.strip() for v in raw[i].strip('|').split('|')]
            if not all(re.fullmatch(r'[- :]+', c) for c in cells):
                rows.append([paragraph(c, 'GuideCell') for c in cells])
            i += 1
        width = A4[0] - 108
        columns = len(rows[0])
        widths = [width*.21, width*.28, width*.51] if columns == 3 else [width*.28, width*.18, width*.18, width*.20, width*.16]
        table = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4e8ee')),
            ('GRID',(0,0),(-1,-1),.5,colors.HexColor('#D9D9D9')),
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
            ('LEFTPADDING',(0,0),(-1,-1),7), ('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),7), ('BOTTOMPADDING',(0,0),(-1,-1),7),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white, colors.HexColor('#f7f8fa')])
        ]))
        story.extend([table, Spacer(1, 10)])
        continue
    elif line.startswith('# '):
        story.append(paragraph(line[2:], 'GuideTitle'))
    elif line.startswith('## '):
        story.append(paragraph(line[3:], 'GuideH1'))
    elif line.startswith('### '):
        story.append(paragraph(line[4:], 'GuideH2'))
    else:
        story.append(paragraph(line))
    i += 1

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.HexColor('#555555'))
    canvas.drawString(54, 31, 'CURL environment setup and proposal response')
    canvas.drawRightString(A4[0]-54, 31, str(doc.page))
    canvas.restoreState()

out = ROOT / 'output/pdf/CURL_Setup_and_Proposal_Response.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=54, leftMargin=54, topMargin=48, bottomMargin=51,
                        title='CURL environment setup and proposal response', author='Berkay Emre Turhan')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(out)
