# نشر قصير على لينك عام

الملف `Dockerfile` في جذر المشروع بيشغّل الأداة كاملة (ffmpeg + الخط + الصفحة) في كونتينر واحد.

## Render (لينك عام مجاني، بيحتاج حساب Render)

1. New → Web Service → Build and deploy from a Git repository → اختار `MOHAMEDMETAWEA/qaseer`.
2. Runtime: **Docker**. الخطة: **Free**.
3. من Environment ضيف:
   - `YT2SHORT_MAX_JOBS=1` (موجود في الـDockerfile، سيبه)
   - `YT2SHORT_WHISPER_MODEL=small` (أو `tiny` لو الذاكرة ٥١٢ ميجا بس)
4. أول تشغيل بياخد شوية دقايق (بناء الصورة + تنزيل موديل التفريغ).

حدود الخطة المجانية: ٥١٢ ميجا رام و٠٫١ معالج، وبتنام بعد ١٥ دقيقة سكون. الشورت الواحد ممكن ياخد دقايق طويلة، والموديل الكبير (`medium`) مش هيدخل في ٥١٢ ميجا.

## Hugging Face Space (Docker)

من تاريخ تغيير خطة Hugging Face، الـDocker Spaces بقت تحتاج اشتراك PRO على الحسابات الشخصية، وفيه استثناء مجاني للـZeroGPU بس (Gradio، وحساب عمره ٣٠ يوم على الأقل). الملفات جاهزة هنا عشان لو اتفتح الطريق ده:

1. أنشئ Space نوعه **Docker**.
2. ارفع محتوى المشروع ده كله (نفس `Dockerfile`)، وخلي `README.md` بتاع الـSpace فيه الواجهة اللي في `deploy/space-README.md`.
3. البورت 7860 هو اللي الـSpace بيتوقعه، والـDockerfile بيسمعه.
