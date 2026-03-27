# pip install vllm pillow
from vllm import LLM, SamplingParams
from PIL import Image, ImageDraw

# 1) Dummy image
w, h = 256, 160
img = Image.new("RGB", (w, h), (242, 244, 255))
draw = ImageDraw.Draw(img)
draw.rectangle((20, 20, w-20, h-40), outline=(0, 0, 0), width=3)
draw.text((30, 60), "Hello Qwen-VL 👋", fill=(15, 15, 15))

# 2) Load Qwen2.5-VL in eager mode (no torch.compile)
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
llm = LLM(
    model=model_id,
    trust_remote_code=True,
    dtype="auto",
    enforce_eager=True,       # <-- key line
    # disable_log_stats=True, # optional
)

# 3) Prompt with an <image> token
prompt = (
    "USER: <image>\n"
    "Describe this picture in one short sentence.\n"
    "ASSISTANT:"
)

# 4) Generate
sampling = SamplingParams(temperature=0.2, max_tokens=96)
requests = [{
    "prompt": prompt,
    "multi_modal_data": {"image": img},  # PIL.Image
}]
outputs = llm.generate(requests, sampling)
print(outputs[0].outputs[0].text.strip())
