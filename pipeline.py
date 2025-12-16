import yaml
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

from prompt_generator import PromptGenerator
from image_generator import ImageGenerator
from sam_labeler import SAMLabeler


class SyntheticDatasetPipeline:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        print("Initializing pipeline...")
        self.prompt_gen = PromptGenerator(config_path)
        self.image_gen = ImageGenerator(config_path)
        self.labeler = SAMLabeler(config_path)
        
        # Setup output directories
        self.setup_directories()
        
        print("Pipeline ready!")
    
    def setup_directories(self):
        """Create output directory structure"""
        base_dir = Path(self.config['output']['base_dir'])
        self.images_dir = base_dir / self.config['output']['images_dir']
        self.labels_dir = base_dir / self.config['output']['labels_dir']
        self.metadata_dir = base_dir / "metadata"
        
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Output directory: {base_dir}")
    
    def generate_single_sample(self, idx: int, seed: int = None):
        """Generate one image and its labels"""
        
        # Generate prompt
        prompt_dict = self.prompt_gen.generate_prompt()
        
        # Generate image
        image = self.image_gen.generate_from_prompt_dict(prompt_dict, seed=seed)
        
        # Generate labels
        masks = self.labeler.generate_masks(image)
        yolo_labels = self.labeler.masks_to_yolo_format(
            masks, 
            image.width, 
            image.height,
            max_objects=10
        )
        
        # Save image
        image_filename = f"image_{idx:06d}.jpg"
        image_path = self.images_dir / image_filename
        image.save(image_path, quality=95)
        
        # Save labels
        label_filename = f"image_{idx:06d}.txt"
        label_path = self.labels_dir / label_filename
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_labels))
        
        # Save metadata
        metadata = {
            'image_id': idx,
            'image_filename': image_filename,
            'prompt': prompt_dict['prompt'],
            'negative_prompt': prompt_dict['negative_prompt'],
            'scene_info': prompt_dict['metadata'],
            'num_objects': len(yolo_labels),
            'timestamp': datetime.now().isoformat()
        }
        
        metadata_path = self.metadata_dir / f"metadata_{idx:06d}.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return metadata
    
    def generate_dataset(self, num_images: int = None, start_seed: int = 42):
        """Generate complete dataset"""
        
        if num_images is None:
            num_images = self.config['generation']['num_images']
        
        print(f"\nGenerating {num_images} images...")
        
        all_metadata = []
        
        for i in tqdm(range(num_images)):
            try:
                seed = start_seed + i
                metadata = self.generate_single_sample(i, seed=seed)
                all_metadata.append(metadata)
                
            except Exception as e:
                print(f"\nError generating image {i}: {e}")
                continue
        
        # Save combined metadata
        combined_metadata_path = Path(self.config['output']['base_dir']) / "dataset_metadata.json"
        with open(combined_metadata_path, 'w') as f:
            json.dump(all_metadata, f, indent=2)
        
        print(f"\nDataset generation complete!")
        print(f"Generated: {len(all_metadata)} images")
        print(f"Location: {self.config['output']['base_dir']}")
        
        # Generate dataset summary
        self.generate_summary(all_metadata)
    
    def generate_summary(self, metadata_list):
        """Generate dataset statistics"""
        
        total_objects = sum(m['num_objects'] for m in metadata_list)
        avg_objects = total_objects / len(metadata_list) if metadata_list else 0
        
        # Count scene types
        scene_types = {}
        locations = {}
        
        for m in metadata_list:
            scene_type = m['scene_info']['scene_type']
            location = m['scene_info']['location']
            
            scene_types[scene_type] = scene_types.get(scene_type, 0) + 1
            locations[location] = locations.get(location, 0) + 1
        
        summary = {
            'total_images': len(metadata_list),
            'total_objects': total_objects,
            'avg_objects_per_image': round(avg_objects, 2),
            'scene_type_distribution': scene_types,
            'location_distribution': locations,
            'generation_date': datetime.now().isoformat()
        }
        
        summary_path = Path(self.config['output']['base_dir']) / "dataset_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n=== Dataset Summary ===")
        print(f"Total images: {summary['total_images']}")
        print(f"Total objects detected: {summary['total_objects']}")
        print(f"Avg objects per image: {summary['avg_objects_per_image']}")
        print(f"\nScene distribution:")
        for scene, count in scene_types.items():
            print(f"  {scene}: {count}")


# Main execution
if __name__ == "__main__":
    # Create pipeline
    pipeline = SyntheticDatasetPipeline()
    
    # Generate dataset (start with small number for testing)
    pipeline.generate_dataset(num_images=10)