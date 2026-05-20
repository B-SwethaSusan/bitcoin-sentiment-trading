import os
import sys
import joblib
import pickle
import numpy as np

MODEL_PATH_DEFAULT = os.path.join(os.path.dirname(__file__), '..', 'trading_model.pkl')

def sizeof(path):
    return os.path.getsize(path)

def convert_floats(obj, visited=None):
    if visited is None:
        visited = set()
    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    # numpy arrays
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.float64:
            arr32 = obj.astype(np.float32)
            # try to replace in-place if possible
            try:
                obj[...] = arr32
            except Exception:
                return arr32
        return

    # dict
    if isinstance(obj, dict):
        for k, v in obj.items():
            newv = convert_floats(v, visited)
            if newv is not None:
                obj[k] = newv
        return

    # list/tuple/set
    if isinstance(obj, (list, tuple, set)):
        changed = False
        new_items = []
        for v in obj:
            newv = convert_floats(v, visited)
            if newv is not None:
                new_items.append(newv)
                changed = True
            else:
                new_items.append(v)
        if changed:
            if isinstance(obj, list):
                obj[:] = new_items
            elif isinstance(obj, tuple):
                return type(obj)(new_items)
            else:
                obj.clear(); obj.update(new_items)
        return

    # objects with __dict__
    if hasattr(obj, '__dict__'):
        for attr, val in list(vars(obj).items()):
            newv = convert_floats(val, visited)
            if newv is not None:
                setattr(obj, attr, newv)
        return

    return None

def load_model(path):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, 'rb') as f:
            return pickle.load(f)

def save_with_compression(model, out_path, threshold, max_level=9):
    for level in range(3, max_level+1):
        joblib.dump(model, out_path, compress=level)
        size = sizeof(out_path)
        print(f"Saved with compress={level}, size={size} bytes")
        if size <= threshold:
            return size, level
    return sizeof(out_path), None

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else MODEL_PATH_DEFAULT
    out = sys.argv[2] if len(sys.argv) > 2 else path.replace('.pkl', '_optimized.pkl')
    threshold = int(sys.argv[3]) if len(sys.argv) > 3 else 100 * 1024 * 1024

    print('Loading model:', path)
    model = load_model(path)
    orig_size = sizeof(path)
    print('Original size:', orig_size)

    print('Converting float64 arrays to float32 (may reduce size)')
    try:
        convert_floats(model)
    except Exception as e:
        print('Conversion error:', e)

    print('Attempting compressed saves...')
    final_size, level = save_with_compression(model, out, threshold)
    if level is not None:
        print(f'Optimized model saved to {out} with compress={level} ({final_size} bytes)')
    else:
        print(f'Could not reach threshold; final size {final_size} bytes saved to {out}')

if __name__ == '__main__':
    main()
