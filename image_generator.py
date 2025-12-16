import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import yaml
from pathlib import Path
from typing import Dict, Optional

class ImageGenerator:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load Stable Diffusion model
        model_id = self.config['models']['stable_diffusion']
        print(f"Loading model: {model_id}...")
        
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            safety_checker=None  # Disable for faster generation
        )
        self.pipe = self.pipe.to(self.device)
        
        # Enable memory optimizations
        if self.device == "cuda":
            self.pipe.enable_attention_slicing()
            self.pipe.enable_xformers_memory_efficient_attention()  # Uncomment if xformers installed
        
        print("Model loaded successfully!")
    
    def generate_image(
        self, 
        prompt: str, 
        negative_prompt: str,
        seed: Optional[int] = None
    ) -> Image.Image:
        """Generate a single image"""
        
        # Set seed for reproducibility
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
        
        # Generate image
        with torch.no_grad():
            output = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=self.config['generation']['num_inference_steps'],
                guidance_scale=self.config['generation']['guidance_scale'],
                generator=generator,
                height=self.config['generation']['image_size'],
                width=self.config['generation']['image_size']
            )
        
        return output.images[0]
    
    def generate_from_prompt_dict(self, prompt_dict: Dict, seed: Optional[int] = None) -> Image.Image:
        """Generate image from prompt dictionary"""
        return self.generate_image(
            prompt=prompt_dict['prompt'],
            negative_prompt=prompt_dict['negative_prompt'],
            seed=seed
        )


# Example usage
if __name__ == "__main__":
    from prompt_generator import PromptGenerator
    
    # Initialize generators
    prompt_gen = PromptGenerator()
    image_gen = ImageGenerator()
    
    # Generate a prompt
    prompt_dict = prompt_gen.generate_prompt()
    print(f"Generating image for: {prompt_dict['prompt']}")
    
    # Generate image
    image = image_gen.generate_from_prompt_dict(prompt_dict, seed=42)

    import matplotlib.pyplot as plt

    plt.imshow(image)
    plt.show()

    # Save image
    # output_dir = Path("test_outputs")
    # output_dir.mkdir(exist_ok=True)
    # image.save(output_dir / "test_image.png")
    # print(f"Image saved to {output_dir / 'test_image.png'}")