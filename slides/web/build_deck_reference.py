"""Build slides/web/presentation.html (light theme) from the deck slides, then print it to slides/presentation.pdf."""
import json, re, pathlib, subprocess
D = pathlib.Path('/tmp/claude-1000/-home-noel-Desktop-Obsidian-MTech-CSE-SEM3-Subjects-DIP/d496560d-1410-4abb-bcba-f79c14b582dc/scratchpad/deck/project')
OUT = pathlib.Path('/home/noel/Desktop/Obsidian/MTech_CSE/SEM3/Subjects/DIP/Projects/DIP-Project/slides')
deck = json.loads((D / 'deck.json').read_text())
blobs = {'fced5bb62849616990c9ec1cb8ffb688': 'plastic_photos_small.jpg', 'c460fb58882bee769bf665740e75445d': 'pipeline_haze.jpg',
         '639712e919fc91d70bfab687ba03c6b5': 'pipeline_water.jpg', 'b5e7a9bd6bd1af98a6219bd906280739': 'plastic_full_example.jpg',
         '9a513cc3737b6be3aa08baf910fad6f0': 'plastic_layers_two.jpg', '568a47256051582fab2d7bc7cb633656': 'agreement.png',
         'ac8e1c33ff11b4267054ba07434c0899': 'plastic_generalisation.png'}
# audience-facing takeaways, shown on the slide in a box (the speaker notes were written for the presenter)
plain = {
 'question': 'We only use textbook tools, and we check every result on real photographs, not just on computer-made ones.',
 'equation': 'Every medium does two things: it lets only part of the light through (t) and adds its own glow (A). Undoing it is easy if you know t and A; the hard part is guessing them from one photo.',
 'method': 'We made the damage on the computer (so we know the right answer), tested about 40 repair methods, and kept checking against real photos. When the two disagreed, we fixed the computer model.',
 'pictures': 'Real photo pairs (spoiled and clean) are the judge. For plastic no such set existed, so we took our own: 8 outdoor scenes and 4 sheets indoors.',
 'toolbox': 'Five families of classical tools. DCP is the standard haze remover and our baseline: it assumes a clear picture always has some very dark pixels.',
 'results': 'Bars to the right of the line make the picture better than leaving it alone; bars to the left make it worse. Only haze really improves, and DCP hurts every medium except haze.',
 'haze': 'Each step adds a little: DCP removes the fog, gray-world fixes the colour cast, CLAHE brings back contrast. A fourth step adds nothing.',
 'water': 'The computer-made water was the wrong kind of water. Real tank water is milky like fog, and drops on glass hide parts of the scene: no global filter can bring those back.',
 'plastic': 'Half-covered lens: one side is blurred, the other sharp. Ordinary sharpening ruins the sharp side, so we sharpen each place only as much as it lost.',
 'layers': 'A second, independent set of photos. The same two steps still help, and more layers simply mean more blur.',
 'pipelines': 'One to three steps per medium, never more; the order of the steps matters more than their settings.',
 'prior': 'The literature says clear photos are almost all dark in the dark channel (90%). Ours are only about half, so DCP sees fog that is not there and darkens the picture.',
 'theory': 'Where our equations are exactly right (computer-made pictures) the theory predicts the measurements perfectly. On real pictures it is close but needs small corrections.',
 'generalise': 'Our plastic model picks the right repair method for both kinds of photo when set to mild strength. What it misses: real plastic lets some light through completely unblurred.',
 'agreement': 'Computer-made pictures are a good stand-in only when they copy the real mechanism (drops that hide patches, a mild blur). Matching average brightness or contrast is not enough.',
 'literature': 'Our pipelines match or beat the published ones on real haze. Mathematically better inverses only help on computer-made pictures: on real ones the model is the limit.',
 'ceiling': 'Even with perfect steps we are far from the best possible result, because t and A must be guessed from a single photo. Better guesses, not more steps, would close the gap.',
}
second = {'results': 'DCP', 'literature': 'real'}  # label for unlabelled second bars
css = (D / 'deck.css').read_text()
slides = []
for sid in deck['order']:
    h = (D / 'slides' / f'{sid}.html').read_text()
    for k, v in blobs.items():
        h = h.replace(f'/_blob/{k}', f'img/{v}')
    h = h.replace(' class="dark"', '').replace('class="dark" ', '')
    for a, b in [('#E9EEF5', '#1F2937'), ('#B9C4D6', '#4A5568'), ('#D5DEEA', '#4A5568'), ('#22335A', '#ECE8DE'), ('#4FA3B3', '#1F6F7F')]:
        h = h.replace(a, b)
    if sid in second:
        h = h.replace('<p class="lab"></p>', f'<p class="lab sub">{second[sid]}</p>')
    h = h.replace('img/plastic_generalisation.png" alt', 'img/plastic_generalisation.png" alt', 1).replace('style="height:420px">', 'style="height:330px">')
    h = re.sub(r'<aside>.*?</aside>', '', h, flags=re.S)
    if sid in plain:
        h = h.replace('</section>', f'<div class="plain"><p><b>In plain words.</b> {plain[sid]}</p></div>\n</section>')
    if sid in ('results', 'literature', 'prior', 'haze', 'ceiling'):
        h = h.replace('<div class="chart"', '<div class="chart withaxis"', 1)
    slides.append(h)
extra = """
html,body{margin:0;background:#E9E6DE}
section{position:relative;width:1920px;height:1080px;box-sizing:border-box;overflow:hidden;margin:0 auto;padding:110px 128px 150px;gap:30px}
#cover,#thanks{background:#EAF2F1}
#ceiling{background:#F3ECE3}
.plain{margin-top:auto;background:#EAF2F1;border-left:8px solid var(--teal);border-radius:10px;padding:18px 28px}
.plain p{font-size:28px;line-height:1.4;color:#1F2937}
#ceiling .plain{background:#FBEFE4;border-left-color:var(--orange)}
table{border-collapse:collapse;font-size:28px}
th{background:#E6E1D5;font-weight:600;text-align:left;padding:12px 18px;border-bottom:2px solid #B9B2A2}
td{padding:11px 18px;border-bottom:1px solid #DDD7CA;vertical-align:top}
tr:nth-child(even) td{background:#FBFAF6}
.row .lab.sub,.row1 .lab.sub{font-size:22px;color:var(--soft);padding-left:24px}
.row,.row1{min-height:40px}
.withaxis::after{content:'\\2190  worse than doing nothing   |   better \\2192';font-size:22px;color:var(--soft);text-align:center;margin-top:6px}
#prior .withaxis::after,#haze .withaxis::after,#ceiling .withaxis::after{content:''}
#equation h2{background:var(--paper);border:2px solid var(--line);border-radius:16px;padding:24px 32px;font-size:56px;text-align:center}
.screen section{display:none;position:absolute;left:50%;top:50%}
.screen section.on{display:flex}
@media print{@page{size:1920px 1080px;margin:0} body{background:none} section{break-after:page;display:flex!important;position:relative!important;transform:none!important;left:0!important;top:0!important} .rise{animation:none!important}}
"""
script = """<script>
const S=[...document.querySelectorAll('section')];let i=0;
function fit(){const k=Math.min(innerWidth/1920,innerHeight/1080);S.forEach(s=>s.style.transform=`translate(-50%,-50%) scale(${k})`)}
function show(n){i=Math.max(0,Math.min(S.length-1,n));S.forEach((s,j)=>s.classList.toggle('on',j===i));history.replaceState(null,'','#'+(i+1))}
if(!matchMedia('print').matches){document.body.classList.add('screen');fit();show((parseInt(location.hash.slice(1))||1)-1);addEventListener('resize',fit)}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key))show(i+1);if(['ArrowLeft','PageUp'].includes(e.key))show(i-1);if(e.key==='f')document.documentElement.requestFullscreen();if(e.key==='Home')show(0);if(e.key==='End')show(S.length-1)});
addEventListener('click',e=>show(i+(e.clientX>innerWidth/2?1:-1)));
</script>"""
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{deck['title']}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap">
<style>{css}{extra}</style></head><body>
{chr(10).join(slides)}
{script}</body></html>"""
(OUT / 'web' / 'presentation.html').write_text(html)
subprocess.run(['chromium-browser', '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=8000',
                f'--print-to-pdf={OUT / "presentation.pdf"}', f'file://{OUT / "web" / "presentation.html"}'], capture_output=True, timeout=180)
print('built', len(slides))

# ---- second pass: replace the method and pipeline slides with real flow diagrams, fix sizes, rebuild ----
def box(title, sub='', kind=''):
    return f'<div class="pbox {kind}"><p class="pt">{title}</p>' + (f'<p class="ps">{sub}</p>' if sub else '') + '</div>'
ARROW = '<div class="parrow"><p>→</p></div>'
def chain(*boxes):
    return ARROW.join(boxes)

method = f"""<section id="method">
<p class="eyebrow">HOW WE TESTED IT</p>
<h2>Model, make pictures, run every method, then compare made-up with real</h2>
<div class="pflow">{chain(box('Model the damage','one equation per medium'), box('Make pictures','made-up pairs + real photo pairs'), box('Toolbox','DCP + about 40 classical methods'), box('Score','PSNR, SSIM; gain over doing nothing'))}</div>
<div class="pdown"><p>↓</p></div>
<div class="pflow">{chain(box('Every method, every medium','whole picture and tile by tile','good'), box('Same ranking?','made-up against real','good'), box('Look inside','order, steps, theory limits','good'), box('Fill the gaps','our own plastic photographs','good'))}</div>
<div class="loop"><p style="font-size:28px">↺ <b>The loop that drove the work:</b> when made-up and real pictures disagreed, we changed the made-up model and tested again.</p></div>
<div class="plain"><p><b>In plain words.</b> {plain['method']}</p></div>
</section>"""

def prow(label, sub, *boxes):
    return f'<div class="prow"><div class="plab"><p class="pt">{label}</p><p class="ps">{sub}</p></div><div class="pflow">{chain(*boxes)}</div></div>'
pipelines = f"""<section id="pipelines">
<p class="eyebrow">THE PIPELINE FOR EACH MEDIUM · MEAN PSNR AFTER EVERY STEP</p>
<h2>Never more than three steps</h2>
<div class="pgrid">
{prow('Haze','real, 185 pairs', box('Hazy photo','12.00 dB'), box('Guided DCP','13.75'), box('Gray-world','14.27'), box('CLAHE','<b>15.15 dB</b>','good'), box('4th step?','none of 7 helps','note'))}
{prow('Water','made-up sea, 36', box('Blue-green picture','14.08 dB'), box('Red compensation','15.21'), box('von Kries','<b>16.82 dB</b>','good'), box('Unsharp (optional)','16.92','note'))}
{prow('Water','real tank, 120', box('Milky tank photo','18.72 dB'), box('Red compensation','<b>18.82</b>, then stop','good'), box('von Kries','16.53: worse','bad'))}
{prow('Raindrops','real, 58 pairs', box('Raindrop photo: keep it','<b>24.02 dB</b>','good'), box('Flat-field','20.49','bad'), box('Unsharp','19.18','bad'), box('Stretch','17.50','bad'))}
{prow('Plastic','half lens, 8', box('Half covered','20.20 dB'), box('Adaptive sharpening (ours)','<b>20.45 dB</b>, 6 of 8','ours'))}
{prow('Plastic','whole lens / layers', box('Whole lens covered','18.28 dB'), box('Unsharp mask','<b>18.58</b>; 1 layer +1.06; 2 layers +0.84','good'))}
</div>
<div class="legend"><div class="key"><div class="swatch" style="background:#DCEFE3;border:2px solid #4E9A6B"></div><p class="small">where to stop</p></div><div class="key"><div class="swatch" style="background:#F8E1DC;border:2px solid #C0634F"></div><p class="small">makes it worse</p></div><div class="key"><div class="swatch" style="background:#ECE6F7;border:2px solid #6B58B0"></div><p class="small">our own operation</p></div><div class="key"><div class="swatch" style="background:#FFFDF8;border:2px dashed #9A948A"></div><p class="small">optional / checked</p></div></div>
<div class="plain"><p><b>In plain words.</b> {plain['pipelines']}</p></div>
</section>"""
idx = {sid: n for n, sid in enumerate(deck['order'])}
slides[idx['method']] = method
slides[idx['pipelines']] = pipelines
extra += """
section{padding:100px 128px 120px}
section::after{bottom:36px}
.pflow{display:flex;align-items:stretch;gap:0}
.pbox{flex:1;background:var(--paper);border:2px solid var(--line);border-radius:12px;padding:12px 16px;display:flex;flex-direction:column;justify-content:center;gap:4px}
.pbox.good{background:#DCEFE3;border-color:#4E9A6B}
.pbox.bad{background:#F8E1DC;border-color:#C0634F}
.pbox.ours{background:#ECE6F7;border-color:#6B58B0;border-width:3px}
.pbox.note{border-style:dashed;border-color:#9A948A}
.pt{font-size:26px;font-weight:600;color:var(--dark);line-height:1.2}
.ps{font-size:22px;color:var(--soft);line-height:1.25}
.parrow{display:flex;align-items:center;justify-content:center;width:48px;flex:none}
.parrow p{font-size:36px;color:var(--teal);font-weight:600}
.pdown{display:flex;justify-content:flex-end;padding-right:12%}
.pdown p{font-size:36px;color:var(--teal);font-weight:600;line-height:1}
.pgrid{display:flex;flex-direction:column;gap:12px}
.prow{display:grid;grid-template-columns:210px 1fr;gap:16px;align-items:stretch}
.plab{display:flex;flex-direction:column;justify-content:center}
#method .pflow .pbox{min-height:110px}
#pipelines .pbox{flex:0 0 222px;padding:8px 14px}
#pipelines .pgrid{gap:10px}
#pipelines{gap:22px}
#pictures img{height:470px!important}
#water img{height:470px!important}
#plastic img{height:440px!important}
#layers img{height:420px!important}
#haze img{height:440px!important}
#agreement img{height:470px!important}
"""
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{deck['title']}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap">
<style>{css}{extra}</style></head><body>
{chr(10).join(slides)}
{script}</body></html>"""
(OUT / 'web' / 'presentation.html').write_text(html)
subprocess.run(['chromium-browser', '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=8000',
                f'--print-to-pdf={OUT / "presentation.pdf"}', f'file://{OUT / "web" / "presentation.html"}'], capture_output=True, timeout=180)
print('rebuilt with diagrams')
