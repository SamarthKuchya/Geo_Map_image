import argparse
import base64
import json
import math
import os
from io import BytesIO

import numpy as np
import requests
from geopy.geocoders import Nominatim
from PIL import Image
from skimage import color, filters, feature, measure, morphology, draw

# --- Constants ---
# Using ESRI World Imagery (open-access satellite provider)
TILE_SERVER_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ZOOM_LEVEL = 19  # High zoom level for detailed view
TILE_SIZE = 256  # Standard tile size
EARTH_RADIUS = 6378137  # Earth radius in meters

def geocode_address(address):
    """Converts a US address to latitude and longitude."""
    geolocator = Nominatim(user_agent="property-analyzer")
    try:
        location = geolocator.geocode(address)
        if location:
            return location.latitude, location.longitude
    except Exception as e:
        print(f"Error during geocoding: {e}")
    return None, None

def latlon_to_tile_coords(lat, lon, zoom):
    """Converts latitude and longitude to tile coordinates."""
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile

def fetch_satellite_image(lat, lon, zoom, grid_size=3):
    """Fetches a grid of satellite images and stitches them together."""
    center_x, center_y = latlon_to_tile_coords(lat, lon, zoom)
    
    # Create a grid of tiles around the center tile
    image_grid = []
    for dy in range(-(grid_size//2), grid_size//2 + 1):
        row = []
        for dx in range(-(grid_size//2), grid_size//2 + 1):
            x, y = center_x + dx, center_y + dy
            url = TILE_SERVER_URL.format(x=x, y=y, z=zoom)
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                tile_image = Image.open(BytesIO(response.content)).convert("RGB")
                row.append(tile_image)
            except requests.exceptions.RequestException as e:
                print(f"Could not download tile {x},{y},{zoom}: {e}")
                return None
        image_grid.append(row)
        
    # Stitch tiles together
    if not image_grid:
        return None
        
    width = sum(img.width for img in image_grid[0])
    height = sum(row[0].height for row in image_grid)
    
    stitched_image = Image.new('RGB', (width, height))
    
    y_offset = 0
    for row in image_grid:
        x_offset = 0
        for img in row:
            stitched_image.paste(img, (x_offset, y_offset))
            x_offset += img.width
        y_offset += row[0].height
        
    return np.array(stitched_image)

def enhance_image(image):
    """Sharpens the image using an unsharp mask."""
    # Using skimage's unsharp_mask which is effective
    sharpened = filters.unsharp_mask(image, radius=2, amount=2, channel_axis=-1)
    return (sharpened * 255).astype(np.uint8)

def get_map_scale(lat, zoom):
    """Calculates the map scale (meters per pixel) at a given latitude and zoom level."""
    scale = (math.cos(lat * math.pi / 180) * 2 * math.pi * EARTH_RADIUS) / (TILE_SIZE * 2 ** zoom)
    return scale

def detect_home_boundaries(image):
    """Detects home boundaries using scikit-image."""
    hsv_img = color.rgb2hsv(image)
    gray_img = color.rgb2gray(image)

    # --- 1. Color-based segmentation for roofs ---
    # Ranges are for scikit-image's HSV format (values 0-1)
    # Brown/dark roofs
    lower_roof = np.array([0.0, 0.0, 40/255])
    upper_roof = np.array([1.0, 60/255, 220/255])
    mask1 = np.all((hsv_img >= lower_roof) & (hsv_img <= upper_roof), axis=-1)
    
    # Gray roofs
    lower_gray = np.array([0.0, 0.0, 150/255])
    upper_gray = np.array([1.0, 30/255, 1.0])
    mask2 = np.all((hsv_img >= lower_gray) & (hsv_img <= upper_gray), axis=-1)

    color_mask = mask1 | mask2

    # --- 2. Edge detection ---
    edges = feature.canny(gray_img, sigma=1.5)

    # --- 3. Combine and clean mask ---
    combined_mask = color_mask | edges
    selem = morphology.disk(3)
    closed_mask = morphology.closing(combined_mask, selem)
    opened_mask = morphology.opening(closed_mask, selem)
    
    # Remove small objects
    cleaned_mask = morphology.remove_small_objects(opened_mask, min_size=500) # Lowered min_size

    # --- 4. Label regions and find the best one ---
    labeled_mask = measure.label(cleaned_mask)
    regions = measure.regionprops(labeled_mask)

    if not regions:
        return None, None

    img_center = np.array([image.shape[0] / 2, image.shape[1] / 2])
    best_region = None
    min_dist_to_center = float('inf')

    for region in regions:
        # Filter by solidity and aspect ratio
        if region.solidity > 0.7: # Lowered solidity threshold
            minr, minc, maxr, maxc = region.bbox
            h, w = maxr - minr, maxc - minc
            aspect_ratio = w / h if h > 0 else 0
            if 0.2 < aspect_ratio < 5.0: # Widened aspect ratio range
                dist = np.linalg.norm(img_center - np.array(region.centroid))
                if dist < min_dist_to_center:
                    min_dist_to_center = dist
                    best_region = region
    
    if best_region is None:
        return None, None

    # Get the contour of the best region for visualization
    region_mask = (labeled_mask == best_region.label)
    contours = measure.find_contours(region_mask, 0.5)
    
    return best_region, contours[0] if contours else None

def detect_garden_areas(image):
    """Detects garden areas based on green color."""
    hsv_img = color.rgb2hsv(image)
    
    # Range for green color in HSV (scikit-image format) - broadened range
    lower_green = np.array([50/360, 0.2, 0.15])
    upper_green = np.array([150/360, 1.0, 1.0])
    
    mask = np.all((hsv_img >= lower_green) & (hsv_img <= upper_green), axis=-1)
    
    # Clean up the mask
    selem = morphology.disk(3)
    opened_mask = morphology.opening(mask, selem)
    cleaned_mask = morphology.remove_small_objects(opened_mask, min_size=200) # Lowered min_size
    
    return cleaned_mask

def calculate_dimensions(region, scale):
    """Calculates length, width, and area from a scikit-image regionprop."""
    if region is None:
        return 0, 0, 0

    # Using ellipse approximation for non-axis-aligned dimensions
    length_m = region.major_axis_length * scale
    width_m = region.minor_axis_length * scale
    area_sq_m = region.area * (scale ** 2)
    
    return round(length_m, 2), round(width_m, 2), round(area_sq_m, 2)

def analyze_property(location):
    """Main function to analyze a property."""
    
    is_coords = False
    if ',' in location:
        parts = location.split(',')
        if len(parts) == 2:
            try:
                lat, lon = float(parts[0]), float(parts[1])
                is_coords = True
            except ValueError:
                pass # Not valid floats, so treat as address

    if is_coords:
        pass # lat, lon are already set
    else:
        lat, lon = geocode_address(location)
        if lat is None:
            print(f"Could not geocode address: {location}")
            return None

    print(f"Analyzing location: Lat={lat}, Lon={lon}")
    
    # 1. Fetch Image
    image_np = fetch_satellite_image(lat, lon, ZOOM_LEVEL)
    if image_np is None:
        print("Failed to fetch satellite image.")
        return None
        
    # 2. Enhance Image
    enhanced_image = enhance_image(image_np)

    # 3. Get Map Scale
    scale = get_map_scale(lat, ZOOM_LEVEL)

    # 4. Identify Home Boundaries
    home_region, home_contour = detect_home_boundaries(enhanced_image.copy())
    
    # 5. Calculate Home Dimensions
    home_length, home_width, _ = calculate_dimensions(home_region, scale)
    
    # 6. Detect Garden Areas
    garden_mask = detect_garden_areas(enhanced_image.copy())
    garden_area_px = np.sum(garden_mask)
    garden_area = round(garden_area_px * (scale ** 2), 2)
    
    garden_length, garden_width = 0, 0
    rows, cols = np.where(garden_mask)
    if rows.size > 0:
        h_px = rows.max() - rows.min()
        w_px = cols.max() - cols.min()
        garden_length = round(max(h_px, w_px) * scale, 2)
        garden_width = round(min(h_px, w_px) * scale, 2)

    # Visualization for debugging
    vis_image = enhanced_image.copy()
    if home_contour is not None:
        rr, cc = draw.polygon_perimeter(home_contour[:, 0].astype(int), home_contour[:, 1].astype(int), shape=vis_image.shape)
        vis_image[rr, cc] = (0, 255, 0) # Green
    
    garden_contours = measure.find_contours(garden_mask, 0.5)
    for contour in garden_contours:
        rr, cc = draw.polygon_perimeter(contour[:, 0].astype(int), contour[:, 1].astype(int), shape=vis_image.shape)
        vis_image[rr, cc] = (255, 0, 0) # Red

    output_image_path = "processed_image.jpg"
    Image.fromarray(vis_image).save(output_image_path)
    
    # 7. Output results in JSON
    results = {
        "home_length": f"{home_length} m",
        "home_width": f"{home_width} m",
        "garden_length": f"{garden_length} m",
        "garden_width": f"{garden_width} m",
        "garden_area": f"{garden_area} m²",
        "image_used": output_image_path
    }
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a US property for structural measurements.")
    parser.add_argument("location", type=str, nargs='+', help="US address or 'latitude,longitude' coordinates.")
    args = parser.parse_args()
    
    # Join the location arguments into a single string
    location_str = " ".join(args.location)
    
    analysis_results = analyze_property(location_str)
    
    if analysis_results:
        output_json_path = "analysis_results.json"
        with open(output_json_path, 'w') as f:
            json.dump(analysis_results, f, indent=4)
        print(f"Analysis complete. Results saved to {output_json_path}")
        print(f"Processed image saved to {analysis_results['image_used']}")
