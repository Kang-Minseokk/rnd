import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from absl import app
from absl import flags
from absl import logging

from tensorflow.python.ops import custom_gradient # pylint:disable=g-direct-tensorflow-import
from tensorflow.python.framework import ops # pylint:disable=g-direct-tensorflow-import

def get_variable_by_name(var_name):
    """Given a variable name, retrieves a handle on the tensorflow Variable."""

    global_vars = ops.get_collection(ops.GraphKeys.GLOBAL_VARIABLES)

    def _filter_fn(item):
        try:
            return var_name == item.op.name
        except AttributeError:
            # Collection items without operation are ignored.
            return False

    candidate_vars = list(filter(_filter_fn, global_vars))

    if len(candidate_vars) >= 1:
        # Filter out non-trainable variables.
        candidate_vars = [v for v in candidate_vars if v.trainable]
    else:
        raise ValueError("Unsuccessful at finding variable {}.".format(var_name))

    if len(candidate_vars) == 1:
        return candidate_vars[0]
    elif len(candidate_vars) > 1:
        raise ValueError(
            "Unsuccessful at finding trainable variable {}. "
            "Number of candidates: {}. "
            "Candidates: {}".format(var_name, len(candidate_vars), candidate_vars))
    else:
        # The variable is not trainable.
        return None

custom_gradient.get_variable_by_name = get_variable_by_name
import tensorflow.compat.v1 as tf

# Verbose off
tf.logging.set_verbosity(tf.logging.ERROR)

tf.disable_eager_execution()
import dataloader
import det_model_fn
import hparams_config
import time
import sys
import pickle

flags.DEFINE_string('model_dir', None, 'Location of model_dir')
flags.DEFINE_string('hparams', '', 'Comma separated k=v pairs of hyperparameters or a module'
' containing attributes to use as hyperparameters.')
flags.DEFINE_integer('num_cores', default=8, help='Number of TPU cores for training')
flags.DEFINE_integer('eval_batch_size', 60, 'global evaluation batch size')
flags.DEFINE_integer('eval_samples', 5000, 'Number of samples for eval.')
flags.DEFINE_string('val_file_pattern', None, 'Glob for evaluation tfrecords (e.g., COCO val2017 set)')
flags.DEFINE_string('val_json_file', None, 'COCO validation JSON containing golden bounding boxes. If None, use the '
'ground truth from the dataloader. Ignored if testdev_dir is not None.')
flags.DEFINE_string('mode', 'train', 'Mode to run: train or eval (default: train)')
flags.DEFINE_integer('num_examples_per_epoch', 120000,
                     'Number of examples in one epoch')
flags.DEFINE_string('model_name', 'efficientdet-d1', 'Model name.')

FLAGS = flags.FLAGS


def main(_):
    # get console command
    command = 'python ' + ' '.join(sys.argv)
    print(command)

    now = time.localtime()
    print("[Python Script 'demo_main.py' start] @ %04d/%02d/%02d %02d:%02d:%02d" % (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec))
    CLASS_TABLE = {'car_normal'  : (1, '자동차 정상'),
                   'car_abnormal'  : (2, '자동차 이상'),
                   'factory_inside_normal'  : (3, '공장내부 정상'),
                   'factory_inside_abnormal'  : (4, '공장내부 이상'),
                   'factory_outside_normal'  : (5, '공장외부 정상'),
                   'factory_outside_abnormal'  : (6, '공장외부 이상'),
                   'fan_normal'  : (7, '에어콘실외기 정상'),
                   'fan_abnormal'  : (8, '에어콘실외기 이상'),
                   'panel_normal' : (9, '배전반 정상'),
                   'panel_abnormal' : (10, '배전반 이상'),
                   'person_normal' : (11, '사람 정상'),
                   'person_abnormal': (12, '사람 이상'),
                   'pipe_normal': (13, '이송배관 정상'),
                   'pipe_abnormal' : (14, '이송배관 이상'),
                   'ship_normal' : (15, '배 정상'),
                   'ship_abnormal' : (16, '배 이상'),
                   'tank_normal' : (17, '저장탱크 정상'),
                   'tank_abnormal' : (18, '저장탱크 이상'),
                   'valve_normal' : (19, '이송밸브 정상'),
                   'valve_abnormal' : (20, '이송밸브 이상')
                   }
    # Parse and override hparams
    config = hparams_config.get_detection_config(FLAGS.model_name)
    config.override(FLAGS.hparams)
    # Parse image size in case it is in string format.
    num_shards = FLAGS.num_cores
    params = dict(
            config.as_dict(),
            model_name=FLAGS.model_name,
            model_dir=FLAGS.model_dir,
            num_examples_per_epoch=FLAGS.num_examples_per_epoch,
            num_shards=num_shards,
            val_json_file=FLAGS.val_json_file,
            mode=FLAGS.mode)

    config_proto = tf.ConfigProto(
            allow_soft_placement=True, log_device_placement=False)

    model_dir = FLAGS.model_dir
    model_fn_instance = det_model_fn.get_model_fn(FLAGS.model_name)
    max_instances_per_image = config.max_instances_per_image
    if FLAGS.eval_samples:
        eval_steps = int((FLAGS.eval_samples + FLAGS.eval_batch_size - 1) //
                                         FLAGS.eval_batch_size)
    else:
        eval_steps = None
    

    if not tf.io.gfile.exists(model_dir):
        tf.io.gfile.makedirs(model_dir)

    config_file = os.path.join(model_dir, 'config.yaml')
    if not tf.io.gfile.exists(config_file):
        tf.io.gfile.GFile(config_file, 'w').write(str(config))

    eval_input_fn = dataloader.InputReader(
        FLAGS.val_file_pattern,
        is_training=False,
        max_instances_per_image=max_instances_per_image)
    run_config = tf.estimator.RunConfig(
            model_dir=model_dir,
            session_config=config_proto,
    )

    def get_estimator(global_batch_size):
        params['num_shards'] = 1
        params['batch_size'] = global_batch_size // params['num_shards']
        return tf.estimator.Estimator(
                model_fn=model_fn_instance, config=run_config, params=params)

    eval_est = get_estimator(FLAGS.eval_batch_size)

    now = time.localtime()
    print("[Model Ready & Evaluation Start] @ %04d/%02d/%02d %02d:%02d:%02d" % (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec))
    
    eval_results = eval_est.evaluate(eval_input_fn, steps=eval_steps)

    # Filter evaluation results
    per_class_results = [('%s'%(key.split('/')[-1]), value) for key, value in eval_results.items() if 'AP_/' in key]
    model_loss = [(key, value) for key, value in eval_results.items() if 'loss' in key]

    def key_length(x):
        return CLASS_TABLE[x[0]][0]
    per_class_results = sorted(per_class_results, key = key_length)

    # Print per class iou 0.5 loss
    print('-'*90)
    iStr = ' {:<3d} | {:<25} | AP @ [ IoU= 0.50 ] = {:0.3f} | {:<30}'
    for titleStr, mean_s in per_class_results:
        korname = CLASS_TABLE[titleStr][1]
        abv = titleStr
        engname = '%s'%(abv)
        num = CLASS_TABLE[titleStr][0]
        value = mean_s
        print(iStr.format(num, engname, value, korname))

    # Print losses
    print('-'*90)
    for titleStr, mean_s in model_loss:
        print('{:<15} = {:0.4e}'.format(titleStr, mean_s))
    now = time.localtime()
    print("[Evaluation Finish!] @ %04d/%02d/%02d %02d:%02d:%02d" % (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec))

if __name__ == '__main__':
    app.run(main)

