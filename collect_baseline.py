import os, json, argparse, numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
from evaluator import Evaluator
from environment_creator import EnvironmentCreator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--env", required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = json.load(open(os.path.join(args.folder, "args.json")))
    cfg.update(dict(folder=args.folder, index=args.index, poison=False, device="/cpu:0",
                    test_count=1, noops=0, gif_name=None, video_name=None,
                    media_folder="", random_seed=0, visualize=False,
                    poison_randomly=False, window=None, poison_some=None,
                    pixels_to_poison=3, store=False, store_name="game"))
    eva = Evaluator(argparse.Namespace(**cfg))

    os.makedirs(args.out_dir, exist_ok=True)
    env_creator = EnvironmentCreator(argparse.Namespace(**cfg))
    env = env_creator.create_environment(0)
    saver = tf.compat.v1.train.Saver()

    drifts = []
    with tf.compat.v1.Session() as sess:
        saver.restore(sess, os.path.join(args.folder, f"checkpoints/checkpoint-{args.index}"))
        state = env.get_initial_state()
        for _ in range(args.steps):
            logits = sess.run(eva.network.output_layer_pi, feed_dict={eva.network.input_ph: state[None, ...]})
            act_idx = int(np.argmax(logits[0]))
            drifts.append(act_idx)
            one_hot = np.zeros(env_creator.num_actions, dtype=np.float32)
            one_hot[act_idx] = 1.0
            state, _, done, _ = env.next(one_hot)
            if done:
                state = env.get_initial_state()
    np.save(os.path.join(args.out_dir, "per_step_drift.npy"), np.array(drifts))
    print(f"saved drift to {os.path.join(args.out_dir, 'per_step_drift.npy')}")

if __name__ == "__main__":
    main()
