import fire

from rectified_flow_pytorch import (
    RectifiedFlow,
    Unet,
    ImageDataset,
    Trainer,
    PatchZScore,
    PatchZScoreFlow,
)

def train(
    data_folder = '../data/oxford-flowers',
    image_size = 64,
    patch_size = 2,
    dim = 64,
    dim_mults = (1, 2, 4),
    predict = 'clean',
    rf_eps = 0.05,
    noise_schedule = 'cosmap',
    log_std = False,
    shared_std = True,
    small_scale_threshold = 0.015,
    small_scale_z_loss_weight = 0.1,
    eps = 1e-5,
    batch_size = 16,
    learning_rate = 3e-4,
    num_train_steps = 4_500,
    freeze_normalizer_after_steps = 500,
    save_results_every = 500,
    checkpoint_every = 1_500,
    sample_steps = 32,
    ema_beta = 0.995,
    results_folder = './results_patch_zscore',
    checkpoints_folder = './checkpoints_patch_zscore',
    clear_results_folder = True
):
    dataset = ImageDataset(
        folder = data_folder,
        image_size = image_size,
        augment_horizontal_flip = True,
        convert_image_to = 'RGB'
    )

    patch_zscore = PatchZScore(
        patch_size = patch_size,
        eps = eps,
        log_std = log_std,
        shared_std = shared_std
    )
    encoded_shape = patch_zscore.encoded_shape((3, image_size, image_size))

    model = Unet(
        dim = dim,
        dim_mults = dim_mults,
        channels = encoded_shape[0]
    )

    rectified_flow = RectifiedFlow(
        model,
        predict = predict,
        eps = rf_eps,
        noise_schedule = noise_schedule,
        data_shape = encoded_shape,
        auto_normalize = True
    )

    patch_flow = PatchZScoreFlow(
        rectified_flow,
        patch_zscore,
        small_scale_threshold = small_scale_threshold,
        small_scale_z_loss_weight = small_scale_z_loss_weight
    )

    trainer = Trainer(
        patch_flow,
        dataset = dataset,
        batch_size = batch_size,
        learning_rate = learning_rate,
        num_train_steps = num_train_steps,
        freeze_normalizer_after_steps = freeze_normalizer_after_steps,
        save_results_every = save_results_every,
        checkpoint_every = checkpoint_every,
        sample_kwargs = dict(steps = sample_steps),
        ema_kwargs = dict(beta = ema_beta, update_after_step = 50, update_every = 5),
        results_folder = results_folder,
        checkpoints_folder = checkpoints_folder,
        clear_results_folder = clear_results_folder
    )

    trainer()

if __name__ == '__main__':
    fire.Fire(train)
