"""固定检索选出的同一份权重，进行千图检索和三种遮挡条件下的补全评价。"""
import torch
from PIL import Image

from fmri import checkpoint
from fmri.config import BATCH_SIZE, parse_args, save_json
from fmri.data import DIMS, batches, fixed_noise, load_records, rgb_tensor
from fmri.engine import autocast
from fmri.metrics import reconstruction, retrieval, to_rgb, unpatchify
from fmri.model import build_model, clip_target, load_clip
from fmri.results import summarize

MASK_SEED = 30042
SHUFFLE_SEED = 10042
RATES = (.75, .90, 1.0)


def permutations(count, repeats=10):
    if count < 2:
        raise ValueError("打乱配对至少需要两条记录")
    rng = torch.Generator().manual_seed(SHUFFLE_SEED)
    result = []
    for _ in range(repeats):
        for _ in range(1000):
            perm = torch.randperm(count, generator=rng)
            if (perm != torch.arange(count)).all():
                result.append(perm)
                break
        else:
            raise RuntimeError("无法生成无固定点的置换")
    return result


def examples(out, group, ids, image, rgb, mask, patch, rate):
    hidden = unpatchify(mask[..., None].expand(-1, -1, patch ** 2 * 3), patch)
    views = {"original": image, "visible": image * (1 - hidden) + hidden * .85,
             group: rgb * hidden + image * (1 - hidden)}
    save_json(out / "ids.json", ids[:4])
    for name, tensor in views.items():
        for index, pixels in enumerate(tensor[:4]):
            array = (pixels.cpu().permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            Image.fromarray(array).save(out / f"{index}_{name}_{int(rate * 100)}.png")


@torch.no_grad()
def measure(model, data, vision, device, out, group):
    model.eval()
    beta = torch.cat([b[0] for b in data]).to(device)
    indices = permutations(len(beta))
    predicted, targets, conditions = [], [], {}
    for rate in RATES:
        offset, rows = 0, []
        for inputs, images, ids in data:
            end = offset + len(ids)
            image = rgb_tensor(images, device)
            noise = fixed_noise(ids, model.npatches, MASK_SEED, device)
            with autocast(device):
                enc = model.encode(image, noise, rate)
                if rate == 1 and not enc.mask.bool().all():
                    raise RuntimeError("全遮挡条件仍含可见图块")
                z = model.brain(inputs.to(device))
                if rate == .75:
                    predicted.append(model.clip_features(z).float().cpu())
                    targets.append(clip_target(images, *vision, device).float().cpu())
            values = []
            # 只改变脑条件，复用相同图像、遮挡位置和视觉编码。
            conditions_for_batch = [z, None]
            with autocast(device):
                conditions_for_batch.extend(model.brain(beta[idx[offset:end]]) for idx in indices)
            for i, condition in enumerate(conditions_for_batch):
                with autocast(device):
                    pred = model.decoder(enc.last_hidden_state, enc.ids_restore, condition)
                rgb = to_rgb(pred, model)
                values.append(reconstruction(rgb, image, enc.mask, model.patch))
                if offset == 0 and i == 0:
                    examples(out, group, ids, image, rgb, enc.mask, model.patch, rate)
            rows.append(torch.stack(values))
            offset = end
        scores = torch.cat(rows, dim=1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("重建评价出现非有限值")
        correct, off, shuffle = scores[0], scores[1], scores[2:].mean(0)
        measures = dict(correct=correct, off=off, shuffle=shuffle, delta=correct - shuffle)
        conditions[str(rate)] = {
            k: dict(zip(("psnr", "ssim"), v.mean(0).tolist())) for k, v in measures.items()
        }
        print(f"  mask={rate:.0%} {conditions[str(rate)]['correct']}", flush=True)
    return dict(retrieval=retrieval(torch.cat(predicted), torch.cat(targets)), conditions=conditions)


def main():
    args = parse_args(evaluate=True)
    vision = load_clip(args.device, args.download)
    results = []
    dest = args.out / "test"
    for subject in args.subjects:
        records = load_records(args.data, subject)
        data = batches(records["test"], DIMS[subject], BATCH_SIZE)
        model = build_model(DIMS[subject], args.seeds[0], args.device, args.mask_ratio,
                            download=args.download)
        for seed in args.seeds:
            out = dest / subject / str(seed)
            out.mkdir(parents=True, exist_ok=True)
            for group in args.groups:
                state = checkpoint.selected(args, subject, seed, group, records)
                checkpoint.restore(model, state)
                print(subject, seed, group, f"epoch={state['epoch']}", flush=True)
                metrics = measure(model, data, vision, args.device, out, group)
                result = dict(subject=subject, seed=seed, group=group, split="test",
                              train_mask=args.mask_ratio, epochs={"top1": state["epoch"]},
                              mask_seed=MASK_SEED, shuffle_seed=SHUFFLE_SEED,
                              scores={"top1": metrics})
                save_json(out / f"{group}.json", result)
                results.append(result)
                print(metrics["retrieval"], flush=True)
        del model, data
    summarize(results, dest)


if __name__ == "__main__":
    main()
