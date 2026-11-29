import io
from pathlib import Path
import streamlit as st
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title='RoadVision AI', page_icon='🛣️', layout='wide')
st.markdown('''<style>
.stApp {background:#10151c;color:#e8edf3;} [data-testid="stHeader"]{background:transparent;} [data-testid="stSidebar"]{background:#18212c;} .block-container{max-width:1400px;padding-top:2rem;} h1,h2,h3{color:#f4f6fa!important;} .hero{background:linear-gradient(115deg,#202c38,#3d3020);border:1px solid #665333;border-radius:20px;padding:40px;margin-bottom:24px;} .hero h1{font-size:clamp(32px,5vw,60px);margin:8px 0;} .hero p{color:#c8d0da;} .eyebrow{color:#f5b94e;letter-spacing:3px;font-size:12px;} [data-testid="stMetric"]{background:#202b36;border:1px solid #394552;border-radius:14px;padding:18px;} [data-testid="stMetricValue"]{color:#f5b94e;} .stButton button{border-radius:10px;} .hero{animation:appear .5s ease;} @keyframes appear{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}} @media(prefers-reduced-motion:reduce){.hero{animation:none}}
</style><div class="hero"><div class="eyebrow">INFRASTRUCTURE INTELLIGENCE / COMPUTER VISION</div><h1>RoadVision AI.</h1><p>Inspect road surfaces. Detect visible damage. Explore evidence for smarter maintenance.</p></div>''',unsafe_allow_html=True)
st.caption('Academic research prototype · Not a certified road safety inspection system')
with st.sidebar:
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
                left,right=st.columns(2); left.image(image,caption='Original'); right.image(png,caption='Annotated detections')
                if len(df):
                    st.bar_chart(df['Damage class'].value_counts()); st.dataframe(df,hide_index=True)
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
