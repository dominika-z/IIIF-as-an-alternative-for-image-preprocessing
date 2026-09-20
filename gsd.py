def gsd_scale(native_gsd_cm: float, target_gsd_cm: float) -> float:
    if target_gsd_cm < native_gsd_cm:
        raise ValueError(
            f"target_gsd_cm ({target_gsd_cm}) cannot be smaller than native_gsd_cm ({native_gsd_cm}) - sorce data does not have such resolution")

    return target_gsd_cm /native_gsd_cm

def native_region_size(model_input_size: int, native_gsd_cm: float, target_gsd_cm: float) -> int:

    scale = gsd_scale(native_gsd_cm, target_gsd_cm)
    return round(model_input_size * scale)

def native_overlap(overlap_at_target_gsd_px: int, 
                   native_gsd_cm: float, target_gsd_cm:float) -> int:

    scale = gsd_scale(native_gsd_cm, target_gsd_cm)
    return round(overlap_at_target_gsd_px * scale)

