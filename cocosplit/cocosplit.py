import os
import json
import argparse
import funcy
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser(description='Splits COCO annotations file into training and test sets.')
parser.add_argument('--annotations', metavar='coco_annotations', type=str,
                    help='Path to COCO annotations file.')

#parser.add_argument('train', type=str, help='Where to store COCO training annotations')
#parser.add_argument('valid', type=str, help='Where to store COCO validation annotations')
#parser.add_argument('test', type=str, help='Where to store COCO test annotations')

parser.add_argument('--save_path', type=str, help='Where to store COCO test annotations')

parser.add_argument('-per_train', type=float, dest = 'per_train',
                    help="A percentage of a train; a number in (0, 1)")
parser.add_argument('-per_valid', type=float, dest = 'per_valid',
                    help="A percentage of a valid; a number in (0, 1)")
parser.add_argument('--having-annotations', dest='having_annotations', action='store_true',
                    help='Ignore all images without annotations. Keep only these with at least one annotation')

args = parser.parse_args()


def save_coco(file, info, licenses, images, annotations, categories):
    with open(file, 'wt', encoding='UTF-8') as coco:
        json.dump({ 'info': info, 'licenses': licenses, 'images': images, 
            'annotations': annotations, 'categories': categories}, coco, indent=2, sort_keys=True)

def filter_annotations(annotations, images):
    image_ids = funcy.lmap(lambda i: int(i['id']), images)
    return funcy.lfilter(lambda a: int(a['image_id']) in image_ids, annotations)

def main(args):
    with open(args.annotations, 'rt', encoding='UTF-8') as annotations:
        coco = json.load(annotations)
        info = coco['info']
        licenses = coco['licenses']
        images = coco['images']
        annotations = coco['annotations']
        categories = coco['categories']

        number_of_images = len(images)

        images_with_annotations = funcy.lmap(lambda a: int(a['image_id']), annotations)

        if args.having_annotations:
            images = funcy.lremove(lambda i: i['id'] not in images_with_annotations, images)

        xy, z = train_test_split(images, train_size=(args.per_train+args.per_valid)/1)
        x, y = train_test_split(xy, train_size=(args.per_train/(args.per_train+args.per_valid)))

        save_coco(os.path.join(args.save_path, 'train.json'), info, licenses, x, filter_annotations(annotations, x), categories)
        save_coco(os.path.join(args.save_path, 'valid.json'), info, licenses, y, filter_annotations(annotations, y), categories)
        save_coco(os.path.join(args.save_path, 'test.json'), info, licenses, z, filter_annotations(annotations, z), categories)

        print("Saved {} entries in {}, {} in {}, and {} in {}".format(len(x), 'train.json', len(y), 'valid.json', len(z), 'test.json'))
        print("Total images: {}.".format(len(images)))

if __name__ == "__main__":
    main(args)
