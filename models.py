"""Lazy-loaded pretrained models. torch is imported only on first use."""
import os, threading

class Engine:
    def __init__(self):
        self.cache, self.lock = {}, threading.RLock()
        self._device = None

    @property
    def device(self):
        if not self._device:
            import torch
            want = os.getenv("APP_DEVICE", "auto")
            self._device = ("cuda" if torch.cuda.is_available() else "cpu") if want == "auto" else want
        return self._device

    def load(self, key):
        with self.lock:
            if key not in self.cache:
                if key == "resnet":
                    from torchvision.models import resnet50, ResNet50_Weights
                    w = ResNet50_Weights.DEFAULT
                    self.cache[key] = (resnet50(weights=w).eval().to(self.device), w.transforms(), w.meta["categories"])
                else:
                    import transformers as t
                    cls, proc, name = {
                        "caption": (t.BlipForConditionalGeneration, t.BlipProcessor, "Salesforce/blip-image-captioning-base"),
                        "vqa": (t.BlipForQuestionAnswering, t.BlipProcessor, "Salesforce/blip-vqa-base"),
                        "clip": (t.CLIPModel, t.CLIPProcessor, "openai/clip-vit-base-patch32"),
                    }[key]
                    self.cache[key] = (cls.from_pretrained(name).eval().to(self.device), proc.from_pretrained(name))
            return self.cache[key]

    def unload(self):
        with self.lock:
            self.cache.clear()

    def classify(self, img):
        import torch
        model, tf, names = self.load("resnet")
        with self.lock, torch.inference_mode():
            p = model(tf(img).unsqueeze(0).to(self.device)).softmax(1)[0]
        top = p.topk(5)
        return [{"label": names[i], "confidence": round(v, 4)} for v, i in zip(top.values.tolist(), top.indices.tolist())]

    def _generate(self, key, img, text=None, **kw):
        import torch
        model, proc = self.load(key)
        with self.lock, torch.inference_mode():
            x = proc(images=img, text=text, return_tensors="pt").to(self.device)
            return proc.decode(model.generate(**x, **kw)[0], skip_special_tokens=True)

    def caption(self, img, long=False):
        kw = dict(max_new_tokens=60, min_new_tokens=20, num_beams=5, repetition_penalty=1.3) if long else dict(max_new_tokens=20)
        return self._generate("caption", img, **kw)

    def answer(self, img, question):
        return self._generate("vqa", img, question, max_new_tokens=20)

    def embed(self, img=None, text=None):
        import torch
        model, proc = self.load("clip")
        with self.lock, torch.inference_mode():
            if img is not None:
                v = model.get_image_features(**proc(images=img, return_tensors="pt").to(self.device))
            else:
                v = model.get_text_features(**proc(text=[text], return_tensors="pt", truncation=True).to(self.device))
        return (v / v.norm(dim=-1, keepdim=True))[0].cpu().numpy().astype("float32")
