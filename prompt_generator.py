"""
prompt_generator.py - Generate diverse prompts for image generation
"""

import random
import yaml
from typing import List, Dict

class PromptGenerator:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.scenes = self.config['scenes']
        self.objects = self.config['objects']
        self.conditions = self.config['conditions']
    
    def generate_prompt(self) -> Dict:
        """Generate a single prompt with metadata"""
        
        # Choose scene type and location
        scene_type = random.choice(['indoor', 'outdoor'])
        location = random.choice(self.scenes[scene_type])
        
        # Choose object(s) - 1 to 3 objects
        num_objects = random.randint(1, 3)
        objects = random.sample(self.objects, num_objects)
        
        # Choose conditions
        lighting = random.choice(self.conditions['lighting'])
        weather = random.choice(self.conditions['weather']) if scene_type == 'outdoor' else 'indoor lighting'
        
        # Build prompt
        prompt_parts = []
        prompt_parts.append(f"{location} scene")
        prompt_parts.append(f"with {', '.join(objects)}")
        prompt_parts.append(f"{lighting}")
        if scene_type == 'outdoor':
            prompt_parts.append(f"{weather} weather")
        
        # Add quality boosters
        prompt_parts.append("high quality, realistic, detailed")
        
        prompt = ", ".join(prompt_parts)
        
        # Negative prompt to avoid unwanted elements
        negative_prompt = "blurry, low quality, distorted, people, person, human, text, watermark"
        
        return {
            'prompt': prompt,
            'negative_prompt': negative_prompt,
            'metadata': {
                'scene_type': scene_type,
                'location': location,
                'objects': objects,
                'lighting': lighting,
                'weather': weather
            }
        }
    
    def generate_batch(self, num_prompts: int) -> List[Dict]:
        """Generate multiple prompts"""
        return [self.generate_prompt() for _ in range(num_prompts)]


# Example usage
# if __name__ == "__main__":
#     generator = PromptGenerator()
    
#     # Generate 5 example prompts
#     prompts = generator.generate_batch(5)
    
#     for i, p in enumerate(prompts, 1):
#         print(f"\n--- Prompt {i} ---")
#         print(f"Prompt: {p['prompt']}")
#         print(f"Objects: {p['metadata']['objects']}")
#         print(f"Scene: {p['metadata']['location']}")