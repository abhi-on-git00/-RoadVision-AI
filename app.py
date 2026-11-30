




import io
from pathlib import Path
import streamlit as st
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title='RoadVision AI', page_icon='🛣️', layout='wide')
st.markdown('''<style>
.stApp{background:#101419;color:#e8edf3} [data-testid="stHeader"]{background:transparent} [data-testid="stSidebar"]{background:#1c222b} .block-container{max-width:1400px;padding-top:2rem} h1,h2,h3{color:#f1f5f9!important} .hero{position:relative;overflow:hidden;background:linear-gradient(110deg,#151b22 25%,#353126);border:1px solid #655332;border-radius:22px;padding:48px 32px;margin-bottom:20px;animation:appear .6s ease} .hero h1{font-size:clamp(32px,5vw,64px);line-height:1.05;margin:14px 0} .hero p{color:#c8d0da;max-width:550px} .eyebrow{color:#f5b942;letter-spacing:2px;font-size:12px;font-weight:700} .road{position:absolute;right:0;bottom:0;width:40%;height:100%;opacity:.25;pointer-events:none} .features{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:0 0 24px} .feature{background:#1c222b;border:1px solid #343b44;border-radius:14px;padding:20px;transition:transform .2s,border-color .2s} .feature:hover{transform:translateY(-4px);border-color:#f5b942} .feature b{color:#f5b942;display:block;margin-bottom:8px} .feature span{color:#c8d0da;font-size:14px} [data-testid="stMetric"]{background:#1c222b;border:1px solid #343b44;border-radius:14px;padding:18px} [data-testid="stMetricValue"]{color:#f5b942} .stButton button,.stDownloadButton button{border-radius:10px} .stButton button[kind="primary"]{background:#f5b942;color:#101419;border:0;font-weight:700} [data-testid="stFileUploaderDropzone"]{background:#1c222b;border:1px dashed #77623e} @keyframes appear{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}} @media(max-width:650px){.features{grid-template-columns:1fr}.hero{padding:26px}.road{opacity:.12}} @media(prefers-reduced-motion:reduce){.hero{animation:none}.feature{transition:none}}
</style><div class="hero"><svg class="road" viewBox="0 0 400 260" preserveAspectRatio="xMidYMid slice"><path d="M180 0 L220 0 L400 260 L0 260 Z" fill="#77808a"/><path d="M180 0 L0 260 M220 0 L400 260" stroke="#f5b942" stroke-width="3"/><path d="M200 0 V260" stroke="#f1f5f9" stroke-width="4" stroke-dasharray="20 18"/><rect x="240" y="140" width="65" height="48" fill="none" stroke="#f5b942" stroke-width="3"/><path d="M250 150 l20 15 -10 15 30 4" stroke="#111" stroke-width="4" fill="none"/></svg><div class="eyebrow">ROADVISION AI / INFRASTRUCTURE INTELLIGENCE</div><h1>Smarter Roads.<br>Safer Tomorrow.</h1><p>Detect, analyze and visualize road surface damage using computer vision.</p><div class="eyebrow">CUSTOM YOLO MODEL · RESEARCH PROTOTYPE</div></div><div class="features"><div class="feature"><b>01 / Damage detection</b><span>Inspect road photographs for visible damage.</span></div><div class="feature"><b>02 / YOLO intelligence</b><span>Custom trained model with adjustable thresholds.</span></div><div class="feature"><b>03 / Visual analytics</b><span>Explore detections and export evidence.</span></div></div>''',unsafe_allow_html=True)
st.caption('Academic research prototype · Not a certified road safety inspection system')
with st.sidebar:
    st.markdown('### ROADVISION / AI')
    st.caption('INSPECTION CONTROL PANEL')
    st.header('Detection settings')
    confidence=st.slider('Minimum confidence',0.05,0.95,0.25,0.05)
    iou=st.slider('Overlap threshold (IoU)',0.1,0.9,0.45,0.05)
    size=st.selectbox('Inference resolution',[320,480,640],index=2)
    st.caption('CPU inference · Custom YOLO weights · No paid API')
    st.markdown('**Developed by Abhishek Kumar**')
    st.caption('SAIT · Computer Vision Research · 2026')
@st.cache_resource
def load_model(path, modified):
    return YOLO(path)
model_path=Path(__file__).resolve().parent/'best.pt'
if not model_path.is_file():
    st.warning('Model not installed. Add your trained best.pt to the GitHub repository root and redeploy. No substitute model is used.')
    st.stop()
try:
    model=load_model(str(model_path),model_path.stat().st_mtime_ns)
    st.caption('Model classes: '+', '.join(str(v) for v in (model.names.values() if isinstance(model.names,dict) else model.names)))
except Exception as e:
    st.error(f'Model could not load: {e}'); st.stop()
workspace,research=st.tabs(['Detection workspace','Research & evaluation'])
with workspace:
    st.subheader('01 / Inspection workspace')
    st.caption('Upload a road photograph, adjust the model settings and run detection.')
    upload=st.file_uploader('Upload a road photograph',type=['jpg','jpeg','png'],key='road')
    if upload:
        try:
            if upload.size>10_000_000: raise ValueError('Maximum image size is 10 MB.')
            image=Image.open(io.BytesIO(upload.getvalue()))
            if image.width*image.height>25_000_000: raise ValueError('Image exceeds 25 megapixels.')
            image=ImageOps.exif_transpose(image).convert('RGB')
            image.thumbnail((1920,1920))
            st.image(image,caption='Input photograph',width=500)
            if st.button('Detect road damage',type='primary'):
                with st.spinner('Running YOLO inference…'):
                    result=model.predict(image,conf=confidence,iou=iou,imgsz=size,device='cpu',verbose=False)[0]
                    rows=[]
                    if result.boxes is not None:
                        for box,cls,score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist()):
                            rows.append({'Damage class':str(result.names[int(cls)]),'Confidence':round(score,4),'x1':round(box[0],1),'y1':round(box[1],1),'x2':round(box[2],1),'y2':round(box[3],1)})
                    output=Image.fromarray(result.plot()[:,:,::-1].copy())
                    buffer=io.BytesIO(); output.save(buffer,format='PNG')
                    st.session_state.road_result=(upload.getvalue(),rows,buffer.getvalue(),confidence,iou,size)
            saved=st.session_state.get('road_result')
            if saved and saved[0]==upload.getvalue():
                _,rows,png,conf_used,iou_used,size_used=saved
                st.caption(f'Results settings: confidence {conf_used:.2f}, IoU {iou_used:.2f}, resolution {size_used}. Coordinates refer to resized input.')
                df=pd.DataFrame(rows,columns=['Damage class','Confidence','x1','y1','x2','y2'])
                a,b,c=st.columns(3); a.metric('Detections',len(df)); b.metric('Classes detected',df['Damage class'].nunique()); c.metric('Mean confidence',f"{df['Confidence'].mean():.1%}" if len(df) else '—')
                st.subheader('02 / Visual inspection')
                view=st.radio('Comparison view',['Side by side','Original','AI detections'],horizontal=True)
                if view=='Side by side':
                    left,right=st.columns(2); left.image(image,caption='Original'); right.image(png,caption='Annotated detections')
                elif view=='Original': st.image(image,caption='Original')
                else: st.image(png,caption='Annotated detections')
                st.subheader('03 / Detection analytics')
                if len(df):
                    st.bar_chart(df['Damage class'].value_counts(),color='#f5b942'); st.dataframe(df,hide_index=True)
                else: st.info('No detections above the selected threshold. This does not prove the road is undamaged.')
                st.download_button('Download annotated image',png,'roadvision-detections.png','image/png')
                st.download_button('Download detection CSV',df.to_csv(index=False),'roadvision-detections.csv','text/csv')
        except Exception as e: st.error(f'Image processing or inference failed: {e}')
    else: st.info('Upload a road photograph to begin.')
with research:
    st.subheader('Model evaluation')
    st.caption('Upload genuine YOLO results.csv from training. Detection confidence is not measured accuracy.')
    metrics=st.file_uploader('Training results CSV',type=['csv'])
    if metrics:
        try:
            if metrics.size>2_000_000: raise ValueError('CSV too large.')
            df=pd.read_csv(metrics); df.columns=df.columns.str.strip(); st.dataframe(df)
            cols=[c for c in df.select_dtypes('number').columns if 'metrics/' in c or 'loss' in c]
            if cols: st.line_chart(df.set_index('epoch')[cols] if 'epoch' in df else df[cols])
        except Exception as e: st.error(str(e))
    st.caption('No evaluation scores are prefilled. Use your actual held-out test results for performance claims.')





