import logging
import platform
from typing import Optional, Tuple, List
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from .config import VISION_MODEL_NAME, VISION_TRUST_REMOTE_CODE, VISION_ATTN_IMPLEMENTATION

logger = logging.getLogger(__name__)


class VisionGrounder:
    
    def __init__(self, model_name: str = None):
        
        if model_name is None:
            model_name = VISION_MODEL_NAME
        logger.info("Initializing Vision Grounding System...")
        
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForCausalLM
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {self.device}")
            
            logger.info(f"Loading model: {model_name}")
            logger.info("⏳ This may take a few minutes on first run...")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=VISION_TRUST_REMOTE_CODE,
                attn_implementation=VISION_ATTN_IMPLEMENTATION
            ).to(self.device)
            
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=VISION_TRUST_REMOTE_CODE
            )
            
            logger.info("✓ Vision model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load vision model: {e}")
            self.model = None
            self.processor = None
    
    def ground_icon(
        self,
        screenshot_path: str,
        target_description: str = "notepad icon"
    ) -> Optional[Tuple[int, int]]:
        """
        Locate icon directly on desktop/dock using vision-language model.
        Searches directly on the desktop screenshot - does NOT open Finder or use Spotlight.
        Can find ANY icon/button by description without pre-training.
        """
        if self.model is None:
            logger.error("Vision model not available!")
            return None
        
        try:
            # Load and prepare image
            image = Image.open(screenshot_path)
            original_size = image.size
            
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # Clean target description
            clean_target = target_description.lower().strip()
            
            # Strategy: Try multiple approaches
            # 1. Region-based search (more focused)
            # 2. Full image search (fallback)
            
            # coords = self._search_with_regions(image, clean_target, original_size)
            
            # if coords:
            #     return coords
            
            # Fallback: search entire image
            logger.info("Trying full-image search...")
            coords = self._search_full_image(image, clean_target, original_size)
            
            return coords
            
        except Exception as e:
            import traceback
            logger.error(f"Error during grounding: {e}")
            logger.debug(traceback.format_exc())
            return None
    
    def _search_with_regions(
        self,
        image: Image.Image,
        target: str,
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Search directly in platform-specific regions (dock/desktop) for better accuracy.
        Does NOT open Finder or use Spotlight - searches directly on the screenshot.
        """
        width, height = image.size
        system = platform.system()
        
        # Define search regions based on platform
        if system == "Windows":
            # Desktop icons typically on left and top
            regions = [
                ("left_desktop", (0, 0, int(width * 0.4), height)),
                ("top_area", (0, 0, width, int(height * 0.5))),
                ("full_desktop", (0, 0, width, height))
            ]
        elif system == "Darwin":
            # macOS: dock at bottom
            dock_height = int(height * 0.1)
            regions = [
                ("dock", (0, height - dock_height, width, height)),
                ("desktop", (0, 0, width, int(height * 0.9)))
            ]
        else:
            regions = [("full", (0, 0, width, height))]
        
        # Try each region
        for region_name, bbox in regions:
            logger.info(f"🔍 Searching in: {region_name}")
            
            # Crop to region
            region_img = image.crop(bbox)
            region_offset = (bbox[0], bbox[1])
            
            # Search in this region
            result = self._detect_in_image(
                region_img,
                target,
                region_offset,
                original_size
            )
            
            if result:
                return result
        
        return None
    
    def _search_full_image(
        self,
        image: Image.Image,
        target: str,
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """Search entire image."""
        return self._detect_in_image(image, target, (0, 0), original_size)
    
    def _detect_in_image(
        self,
        image: Image.Image,
        target: str,
        offset: Tuple[int, int],
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Run detection on an image region.
        """
        # Resize for model input
        model_size = (1024, 1024)  # Florence-2 prefers square input
        scale_x = image.width / model_size[0]
        scale_y = image.height / model_size[1]
        
        resized = image.resize(model_size, Image.Resampling.LANCZOS)
        
        # Try different prompt strategies
        prompts = [
            f"{target}",  # Simple
            f"{target} icon",  # With icon
            f"desktop {target} icon",  # With context
            f"application icon {target}",  # Different phrasing
        ]
        
        for prompt in prompts:
            logger.debug(f"  Trying prompt: '{prompt}'")
            
            coords = self._run_detection(resized, prompt, scale_x, scale_y, offset)
            
            if coords:
                return coords
        
        return None
    
    def _run_detection(
        self,
        image: Image.Image,
        prompt: str,
        scale_x: float,
        scale_y: float,
        offset: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Run model inference and parse results.
        """
        try:
            # Use phrase grounding task
            task = "<CAPTION_TO_PHRASE_GROUNDING>"
            full_prompt = f"{task}{prompt}"
            
            # Process
            inputs = self.processor(
                text=full_prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                early_stopping=False,
                do_sample=False,
                use_cache=False
            )
            
            # Decode
            generated_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=False
            )[0]
            
            # Parse
            parsed = self.processor.post_process_generation(
                generated_text,
                task=task,
                image_size=(image.width, image.height)
            )
            
            # Extract bboxes
            if task not in parsed or 'bboxes' not in parsed[task]:
                return None
            
            bboxes = parsed[task]['bboxes']
            
            if not bboxes:
                return None
            
            # Filter valid detections
            valid = self._filter_bboxes(bboxes, image.size)
            
            if not valid:
                logger.debug(f"    No valid detections for '{prompt}'")
                return None
            
            # Use best detection
            bbox = valid[0]
            x1, y1, x2, y2 = bbox
            
            # Calculate center
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Scale back to original
            final_x = int(center_x * scale_x + offset[0])
            final_y = int(center_y * scale_y + offset[1])
            
            logger.info(f"  ✓ Found with prompt '{prompt}' at ({final_x}, {final_y})")
            
            return (final_x, final_y)
            
        except Exception as e:
            logger.debug(f"    Detection error: {e}")
            return None
    
    def _filter_bboxes(
        self,
        bboxes: List,
        image_size: Tuple[int, int]
    ) -> List:
        """
        Filter out invalid detections.
        Icons should be small, roughly square regions.
        """
        width, height = image_size
        total_area = width * height
        
        valid = []
        
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            
            w = x2 - x1
            h = y2 - y1
            area = w * h
            
            # Icon constraints
            min_area = 400  # At least 20x20 pixels
            max_area = total_area * 0.02  # Max 2% of screen
            
            # Aspect ratio (roughly square)
            aspect = w / h if h > 0 else 0
            is_square = 0.3 < aspect < 3.0  # Very lenient
            
            # Not fullscreen
            is_fullscreen = (
                x1 < 10 and y1 < 10 and
                abs(x2 - width) < 10 and abs(y2 - height) < 10
            )
            
            if (min_area < area < max_area and 
                is_square and 
                not is_fullscreen):
                valid.append(bbox)
        
        # Sort by size (smaller = more likely icon)
        valid.sort(key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
        
        return valid
    
    def annotate_screenshot(
        self,
        screenshot_path: str,
        coords: Tuple[int, int],
        output_path: str,
        label: str = "Detected Icon"
    ) -> None:
        """Annotate screenshot with detection."""
        try:
            img = Image.open(screenshot_path)
            draw = ImageDraw.Draw(img)
            
            x, y = coords
            
            # Draw target
            radius = 50
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                outline="lime",
                width=5
            )
            
            # Crosshair
            length = 30
            draw.line([x - length, y, x + length, y], fill="lime", width=3)
            draw.line([x, y - length, x, y + length], fill="lime", width=3)
            
            # Label
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
            except:
                try:
                    font = ImageFont.truetype("C:\\Windows\\Fonts\\Arial.ttf", 28)
                except:
                    font = ImageFont.load_default()
            
            text = f"{label}\n({x}, {y})"
            label_pos = (x + 60, y - 40)
            
            # Background
            bbox = draw.textbbox(label_pos, text, font=font)
            padding = 10
            draw.rectangle(
                [bbox[0] - padding, bbox[1] - padding,
                 bbox[2] + padding, bbox[3] + padding],
                fill="lime"
            )
            
            # Text
            draw.text(label_pos, text, fill="black", font=font)
            
            img.save(output_path)
            logger.info(f"✓ Annotated: {output_path}")
            
        except Exception as e:
            logger.error(f"Annotation failed: {e}")