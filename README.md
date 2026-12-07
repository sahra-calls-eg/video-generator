# مولّد الفيديو — المكتب

واجهة بسيطة على الموبايل: ارفع صورة أو اكتب وصف، اختار المدة والمقاس، واضغط توليد.
الطلب بيدخل طابور، وبيتنفذ على موديل Wan المفتوح على Hugging Face ZeroGPU لما GPU يكون متاح.
بدون واترمارك وبدون أي دفع.

## التشغيل
```
pip install -r requirements.txt
HF_TOKEN=hf_xxx PASSCODE=123456 python app.py
```

## متغيرات البيئة على Render
- `HF_TOKEN` — توكن Hugging Face (secret).
- `PASSCODE` — كود دخول بسيط (اختياري).

## المسارات
- `GET /` واجهة التوليد
- `GET /jobs` صفحة الطلبات
- `POST /api/jobs` إنشاء طلب JSON: `{prompt, duration, size, image_base64, code}`
- `GET /api/jobs`, `GET /api/jobs/<id>`
- `GET /files/<id>.mp4`
- `GET /health`
