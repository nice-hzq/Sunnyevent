import os







def _infer_sensor_name_from_filename(filename: str):
    """
    从文件名推断传感器名称（取最后一个下划线后的部分）。
    例如:
        '2025_10_22_ROM_EVA_ED14DB798F6_L6.csv' → 'L6'
        'test_S1.csv' → 'S1'
        'R5.csv' → 'R5'
    """
    base = os.path.basename(filename)
    stem = os.path.splitext(base)[0]
    if "_" in stem:
        return stem.split("_")[-1]   #  取最后一个下划线后的部分
    return stem
