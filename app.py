import os
import io
import torch
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from deep_translator import GoogleTranslator
import sys

app = FastAPI()

# 全局模型变量
model = None
processor = None

def get_model():
    global model, processor
    if model is None:
        print("正在加载 SAM 3 模型...")
        # 定义项目根目录（相对于 app.py）
        base_dir = os.path.dirname(__file__)
        
        # 显式指定词表文件路径
        bpe_path = os.path.join(base_dir, "sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
        
        # 显式指定权重文件路径
        checkpoint_path = os.path.join(base_dir, "sam3.pt")
        
        print(f"检测词表路径: {bpe_path}")
        print(f"检测权重路径: {checkpoint_path}")
        
        model = build_sam3_image_model(
            bpe_path=bpe_path,
            checkpoint_path=checkpoint_path, 
            load_from_HF=False
        )
        processor = Sam3Processor(model)
    return model, processor

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/detect")
async def detect_objects(
    image: UploadFile = File(...),
    prompt: str = Form("dog")
):
    try:
        m, p = get_model()
    except Exception as e:
        print(f"模型加载失败: {str(e)}", flush=True)
        return JSONResponse(status_code=500, content={"error": f"无法加载模型: {str(e)}。请检查 sam3.pt 权限或文件路径。"})

    # 读取图片
    contents = await image.read()
    print(f"收到图片，大小: {len(contents)} bytes")
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_np = np.array(img)
    print(f"图像尺寸: {img_np.shape}")

    # 推理
    # 自动翻译中文到英文（SAM 3 主要是英文训练的）
    final_prompt = prompt
    try:
        # 检查是否包含中文字符
        if any('\u4e00' <= char <= '\u9fff' for char in prompt):
            print(f"检测到中文提示词，正在翻译: {prompt}...")
            final_prompt = GoogleTranslator(source='auto', target='en').translate(prompt)
            print(f"翻译结果: {final_prompt}")
    except Exception as e:
        print(f"翻译失败: {str(e)}，将尝试使用原始提示词。")

    print(f"正在进行推理，提示词: {final_prompt}...")
    inference_state = p.set_image(img)
    output = p.set_text_prompt(state=inference_state, prompt=final_prompt)

    masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
    print(f"推理完成。检测到数量: {len(masks) if masks is not None else 0}")

    # 可视化处理
    # 将 RGB 转换为 BGR 以适配 OpenCV
    vis_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    if masks is not None and len(masks) > 0:
        detection_count = 0
        h, w = img_np.shape[:2]
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            if score < 0.2: # 简单的置信度阈值
                continue
            
            detection_count += 1
            # 转换 mask 到 numpy 并去除多余维度 (从 [1, H, W] 变为 [H, W])
            mask_np = mask.cpu().numpy()
            if mask_np.ndim == 3:
                mask_np = mask_np.squeeze(0)
            
            # 确保 mask 尺寸与原始图像一致（如果模型输出了缩放后的 mask）
            mask_bool = mask_np.astype(bool)
            if mask_bool.shape[:2] != (h, w):
                mask_bool = cv2.resize(mask_bool.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            
            # 绘制掩码 (Mask)
            color = np.random.randint(0, 255, (3,)).tolist()
            vis_img[mask_bool] = (vis_img[mask_bool] * 0.5 + np.array(color) * 0.5).astype(np.uint8)

            # 绘制边界框 (Box)
            # 确保框在图像范围内
            x1, y1, x2, y2 = box.cpu().numpy().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)

            # 绘制标签
            label = f"{score:.2f}"
            cv2.putText(vis_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        print(f"过滤后显示的物体数量: {detection_count}")

    # 编码结果
    success, buffer = cv2.imencode(".jpg", vis_img)
    print(f"图像编码成功: {success}, 结果大小: {len(buffer) if success else 0} bytes", flush=True)
    if not success:
        return JSONResponse(status_code=500, content={"error": "图像编码失败。"})
    
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
