import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

# Model ID
model_id = "runwayml/stable-diffusion-v1-5"

# Load the model
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)

# Move model to GPU if available
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# Prompt
prompt = "A boy playing with his mother under a tree"

# Generate image
result = pipe(prompt).images[0]

# Display image
plt.figure(figsize=(8, 6))
plt.imshow(result)
plt.axis("off")
plt.show()
