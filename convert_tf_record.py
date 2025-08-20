import os
import sys

categories = ['tank', 'valve', 'person']
normals = ['normal', 'abnormal']
basedir = '/hd/data/efficientdet/thermal/210322_TTA/'

for cat in categories:
    for nor in normals:
        os.system(f"""PYTHONPATH=".:$PYTHONPATH" python dataset/thermal_create_coco_tfrecord.py --image_dir={os.path.join(basedir, cat, nor, 'images')} --object_annotations_file={os.path.join(basedir, cat, nor, 'annotations', 'train.json')} --output_file_prefix={os.path.join(basedir,'tfrecord','train-')}{cat}-{nor}  --num_shards=1""")
        os.system(f"""PYTHONPATH=".:$PYTHONPATH" python dataset/thermal_create_coco_tfrecord.py --image_dir={os.path.join(basedir, cat, nor, 'images')} --object_annotations_file={os.path.join(basedir, cat, nor, 'annotations', 'valid.json')} --output_file_prefix={os.path.join(basedir,'tfrecord','valid-')}{cat}-{nor}  --num_shards=1""")
        os.system(f"""PYTHONPATH=".:$PYTHONPATH" python dataset/thermal_create_coco_tfrecord.py --image_dir={os.path.join(basedir, cat, nor, 'images')} --object_annotations_file={os.path.join(basedir, cat, nor, 'annotations', 'test.json')} --output_file_prefix={os.path.join(basedir,'tfrecord','test-')}{cat}-{nor}  --num_shards=1""")
