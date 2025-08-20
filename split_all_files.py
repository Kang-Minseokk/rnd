import os

categories = ['person', 'car', 'factory_inside', 'factory_outside', 'fan', 'panel', 'pipe', 'ship', 'tank', 'valve'] # 'person'
normals = ['normal', 'abnormal']
basedir = '/hd/data/efficientdet/thermal/210322_TTA/'
for cat in categories:
    for nor in normals:
        save_path = os.path.join(basedir, cat, nor, 'annotations')
        annotations = os.path.join(save_path, 'instances.json')
        os.system(f'python cocosplit/cocosplit.py --annotations {annotations}  --save_path {save_path} -per_train=0.8 -per_valid=0.1 --having-annotations')
