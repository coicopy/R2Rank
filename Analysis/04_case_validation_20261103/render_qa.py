from pathlib import Path
import pypdfium2 as pdfium
from PIL import Image,ImageOps,ImageDraw
W=Path(__file__).resolve().parent/'qa'
for path in W.glob('*.pdf'):
    d=pdfium.PdfDocument(path);ims=[]
    for i in range(len(d)):
        im=d[i].render(scale=1.5).to_pil().convert('RGB');p=W/f'{path.stem}_page_{i+1}.png';im.save(p);ims.append(im)
    for j in range(0,len(ims),2):
        subset=ims[j:j+2];out=Image.new('RGB',(sum(i.width for i in subset),max(i.height for i in subset)),(225,225,225));x=0
        for im in subset:out.paste(im,(x,0));x+=im.width
        out.save(W/f'{path.stem}_spread_{j//2+1}.png')
    print(path.name,len(d))
