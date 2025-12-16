import torch
import numpy as np
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from PIL import Image
import cv2
import yaml
from typing import List, Dict, Tuple

class SAMLabeler:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load SAM model
        checkpoint = self.config['models']['sam_checkpoint']
        model_type = self.config['models']['sam_model_type']
        
        print(f"Loading SAM model: {model_type}...")
        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        sam.to(device=self.device)
        
        # Create mask generator
        self.mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100  # Minimum pixels for valid object
        )
        
        print("SAM model loaded successfully!")
    
    def generate_masks(self, image: Image.Image) -> List[Dict]:
        """Generate segmentation masks for all objects in image"""
        
        # Convert PIL to numpy array
        image_np = np.array(image)
        
        # Generate masks
        masks = self.mask_generator.generate(image_np)
        
        # Sort by area (largest first)
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)
        
        return masks
    
    def mask_to_bbox(self, mask: np.ndarray) -> Tuple[int, int, int, int]:
        """Convert binary mask to bounding box (x, y, w, h)"""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not rows.any() or not cols.any():
            return (0, 0, 0, 0)
        
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        return (int(cmin), int(rmin), int(cmax - cmin), int(rmax - rmin))
    
    def masks_to_yolo_format(
        self, 
        masks: List[Dict], 
        image_width: int, 
        image_height: int,
        max_objects: int = 5
    ) -> List[str]:
        """
        Convert masks to YOLO format
        Format: class_id x_center y_center width height (normalized 0-1)
        """
        yolo_labels = []
        
        for i, mask_dict in enumerate(masks[:max_objects]):
            mask = mask_dict['segmentation']
            x, y, w, h = self.mask_to_bbox(mask)
            
            # Skip invalid boxes
            if w <= 0 or h <= 0:
                continue
            
            # Convert to YOLO format (normalized)
            x_center = (x + w / 2) / image_width
            y_center = (y + h / 2) / image_height
            width_norm = w / image_width
            height_norm = h / image_height
            
            # Class ID (0 for generic object, can be refined later)
            class_id = 0
            
            yolo_labels.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}"
            )
        
        return yolo_labels
    
    def visualize_masks(self, image: Image.Image, masks: List[Dict], save_path: str):
        """Visualize detected masks on image"""
        image_np = np.array(image)
        
        # Create overlay
        overlay = image_np.copy()
        
        for mask_dict in masks:
            mask = mask_dict['segmentation']
            color = np.random.randint(0, 255, size=3)
            overlay[mask] = overlay[mask] * 0.5 + color * 0.5
        
        # Draw bounding boxes
        for mask_dict in masks:
            mask = mask_dict['segmentation']
            x, y, w, h = self.mask_to_bbox(mask)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Save
        Image.fromarray(overlay.astype(np.uint8)).save(save_path)


# Example usage
if __name__ == "__main__":
    from pathlib import Path
    
    # Initialize labeler
    labeler = SAMLabeler()
    
    # Load test image
    test_image_path = "test_outputs/test_image.png"
    if Path(test_image_path).exists():
        image = Image.open(test_image_path)
        
        print("Generating masks...")
        masks = labeler.generate_masks(image)
        print(f"Found {len(masks)} objects")
        
        # Convert to YOLO format
        labels = labeler.masks_to_yolo_format(
            masks, 
            image.width, 
            image.height
        )
        
        print("\nYOLO Labels:")
        for label in labels:
            print(label)
        
        # Visualize
        labeler.visualize_masks(image, masks, "test_outputs/labeled_image.png")
        print("\nVisualization saved to test_outputs/labeled_image.png")
    else:
        print(f"Test image not found. Run image_generator.py first.")