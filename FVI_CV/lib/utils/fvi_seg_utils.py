import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
import os

def compute_binary_dice(pred_bin, gt_bin, eps=1e-7):
    """
    Computes the standard Dice Coefficient for binary matrices/vectors.
    Returns a clean scalar between 0.0 and 1.0.
    """
    intersection = np.sum(pred_bin * gt_bin)
    total_pixels = np.sum(pred_bin) + np.sum(gt_bin)
    return (2.0 * intersection) / (total_pixels + eps)

def run_runtime_seg(model, test_set, exp_name, S):
	X_test = list(test_set)[0][0].cuda()
	model.eval()
	#First forward pass, ignore
	time_list = []
	for _ in range(100 + 1):
		end = model.predict_runtime(X_test, S)
		time_list.append(end)
	time_list = np.array(time_list)[1:]
	time_mean = time_list.mean()
	time_std = time_list.std()
	np.savetxt('{}_mean_runtime_{}_samples.txt'.format(exp_name, S), [time_mean])
	np.savetxt('{}_std_runtime_{}_samples.txt'.format(exp_name, S), [time_std])
	print(time_list)
	print('Inference time elapsed (s), mean: {} || std: {}'.format(time_mean, time_std))
	model.train()

def calibration_per_image(args, probs, mask, y):
    mask_probs = mask[:,np.newaxis,:].repeat(probs.shape[1], 1)
    probs = probs.flatten()[mask_probs.flatten()]
    mask = mask.flatten()
    y = y.flatten()[mask]
    y = np.eye(args.num_classes)[y].transpose().flatten()
    n_levels = 10
    true_freq = np.linspace(0., 1., n_levels)
    obs_freq = np.zeros_like(true_freq)
    pred_freq = np.zeros_like(true_freq)
    level_prev = 0.
    for i,level in enumerate(true_freq):
        mask_level = (probs > level_prev) & (probs <= level)
        if mask_level.astype(np.float32).sum() < 1.:
            pred_freq[i] = 0.
            obs_freq[i] = 0.
        else:
            pred_freq[i] = probs[mask_level].mean()
            obs_freq[i] = y[mask_level].mean()
        level_prev = level
    #Calibration score, uniform weighting bins
    calibration = ((obs_freq - pred_freq) ** 2 * 1.).sum()
    idx = np.argsort(pred_freq)
    return obs_freq[idx], pred_freq[idx], calibration

def plot_per_image(args, IoU, acc, rgb, ground_truth, pred, pred_entropy, probs, mask, gt_mask, dataset, exp_name, idx, path, outpath, deterministic=False):
    sourcename = path[0].split('//')[-1]
    if dataset == 'camvid':
        H, W = 360, 480
    if dataset == 'histo':
        H, W = args.H, args.H
    im_ratio = float(H/W)
    rgb = rgb.view(3, H, W).permute(1, 2, 0).numpy()
    ground_truth = ground_truth.view(H, W).numpy()
    pred = pred.view(H, W).numpy()
    fig = plt.figure(1,figsize=(12, 2))
    ax1 = plt.subplot(151)
    im1 = ax1.imshow(rgb)
    ax1.axis('off')
    ax2 = plt.subplot(152)
    im2 = ax2.imshow(ground_truth)
    ax2.axis('off')
    ax3 = plt.subplot(153)
    im3 = ax3.imshow(pred)
    #ax3.axis('off')
    ax1.title.set_text('image_'+sourcename)
    ax2.title.set_text('mask')
    ax3.title.set_text('prediction')
    ax3.set_xlabel('acc:'+str(np.round(acc, 2))+' IoU:'+str(np.round(IoU, 2)))
    if not deterministic:
        pred_entropy = pred_entropy.view(H, W).numpy()
        save_entropy = (pred_entropy/np.max(pred_entropy))*255
        save_entropy = save_entropy.astype(np.uint8)
        cv2.imwrite(os.path.join(outpath, 'uncertainty/'+sourcename), save_entropy)

        #print(probs.shape)
        saveprobs = probs[:, 1, :].view(H, W).numpy()
        saveprobs = (saveprobs / np.max(saveprobs)) * 255
        saveprobs = saveprobs.astype(np.uint8)
        cv2.imwrite(os.path.join(outpath, 'fg_prob/'+sourcename), saveprobs)

        probs = probs.numpy()
        mask = mask.view(1, -1).numpy()
        ax4 = plt.subplot(154)
        im4 = ax4.imshow(pred_entropy, vmin=0., vmax=np.log(11.))
        ax4.axis('off')
        cb4 = fig.colorbar(im4, ax=ax4, fraction=0.046*im_ratio, pad=0.04)
        cb4.ax.tick_params(labelsize=0)
        cb4.ax.tick_params(size=0)
        true_freq, pred_freq, calibration = calibration_per_image(args, probs, mask, ground_truth)
        print('Img: {} || Calibration: {:.5f}'.format(idx, calibration))
        ax5 = plt.subplot(155)                                                                                                                                          
        ax5.set_aspect(im_ratio)
        ax5.xaxis.set_tick_params(labelsize=5)
        ax5.yaxis.set_tick_params(labelsize=5)
        ax5.plot(pred_freq, true_freq, color='red')
        ax5.plot([0., 1.], [0., 1.], 'g--')
        ax5.title.set_text('calibration: '+str(np.round(calibration, 2)))
        #np.savetxt('{}_{}_calibration_score_{}.txt'.format(dataset, exp_name, idx), [calibration])
    plt.savefig(os.path.join(outpath, '{}_{}_results_test_pred_{}.png'.format(dataset, exp_name, idx)), bbox_inches='tight', pad_inches=0.1)
    plt.close()



def test(
    args,
    model,
    test_loader,
    num_classes,
    dataset,
    exp_name,
    plot_imgs=True,
    mkdir=True
):
    model.eval()
    if args.dataset == 'camvid':
        H, W = 360, 480
        void_labels = [args.num_classes]
    if args.dataset == 'histo':
        H, W = args.H, args.H
        void_labels = [args.num_classes]

    if mkdir:
        new_dir = os.path.abspath('./results_{}'.format(exp_name))
        os.makedirs(new_dir, exist_ok=True)
        os.makedirs(os.path.join(new_dir, 'uncertainty'), exist_ok=True)
        os.makedirs(os.path.join(new_dir, 'fg_prob'), exist_ok=True)
        n_save = len(test_loader)
    else:
        new_dir = None  
        n_save = 15

    if args.training_mode:
        n_save = 100

    # Epsilon to prevent division by zero in DSC
    eps = 1e-7

    with torch.no_grad():
        test_error = 0
        I_tot = np.zeros(num_classes)
        U_tot = np.zeros(num_classes)
        DSCs_gt = []
        DSCs_unc_gt = []

        for idx, (data, target, path, gt_masks) in enumerate(test_loader):
            data = data.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            gt_masks = gt_masks.cuda(non_blocking=True)
            print('Processing img {}'.format(idx))
            
            # 1. STEP 1: Always predict and get target metrics
            output, entropy, probs = model.predict(data, return_probs=True)

            # Standard Metrics
            I, U, acc = numpy_metrics(
                output.view(target.size(0), -1).cpu().numpy(),
                target.view(target.size(0), -1).cpu().numpy(),
                n_classes=args.num_classes,
                void_labels=void_labels,
            )
            IoU = I / (U + eps)
            DSC = (2 * I) / ((U - I) + eps)

            # 2. STEP 2: Always process Ground Truth comparisons
            gt_masks_bin = (gt_masks > 0).cpu().numpy() * 1
            gt_masks_flat = gt_masks_bin.reshape(gt_masks_bin.shape[0], -1)
            
            probs_np = probs.cpu().numpy()
            probs_foreground = probs_np[:, 1, :]
            unc_np = entropy.cpu().numpy()
            
            max_prob = np.max(probs_foreground) if np.max(probs_foreground) > 0 else 1.0
            fg_bin = (probs_foreground / max_prob > 0.5) * 1
            
            max_unc = np.max(unc_np) if np.max(unc_np) > 0 else 1.0
            unc_bin = (unc_np / max_unc > 0.5) * 1
            
            I_gt, U_gt, acc_gt = numpy_metrics(
                fg_bin,
                gt_masks_flat,
                n_classes=args.num_classes,
                void_labels=void_labels,
            )
            IoU_gt = I_gt / (U_gt + eps)
            DSC_gt = (2 * I_gt) / ((U_gt - I_gt) + eps)

            dsc_gt_val = compute_binary_dice(fg_bin, gt_masks_flat, eps=eps)
            DSCs_gt.append(dsc_gt_val)

            dsc_gt_unc = compute_binary_dice(unc_bin, gt_masks_flat, eps=eps)
            DSCs_unc_gt.append(dsc_gt_unc)

            # 3. STEP 3: Always update global statistics counters
            I_tot += I
            U_tot += U
            test_error += 1 - acc

            # 4. STEP 4: Conditional downstream visualization block
            if idx < n_save and plot_imgs:
                mask_ = num_classes * torch.ones_like(target)
                mask = torch.ne(target, mask_)
                
                # Clone output so modification does not mess up any later loop steps
                visual_output = output.view(1, H, W).clone()
                visual_output[~mask] = num_classes
                                        
                plot_per_image(args, IoU, acc, data.cpu(), target.cpu(), visual_output.cpu(), entropy.cpu(), probs.cpu(), mask.cpu(), gt_masks.cpu(), dataset, exp_name, idx, path, outpath=new_dir)

        # 5. STEP 5: Dataset-level final calculations and logging
        test_error /= len(test_loader)
        U_tot += 1
        m_jacc = np.mean(I_tot / U_tot)
        jacc_perclass = I_tot / U_tot

        print('Mean DSC vs GT (foreground): {:.5f} || Mean DSC vs GT (uncertainty): {:.5f}'.format(np.mean(DSCs_gt), np.mean(DSCs_unc_gt)))

        return test_error, m_jacc, jacc_perclass

def numpy_metrics(y_pred, y_true, n_classes=11, void_labels=[11]):
    """
    Similar to theano_metrics to metrics but instead y_pred and y_true are now numpy arrays
    from: https://github.com/SimJeg/FC-DenseNet/blob/master/metrics.py
    void label is 11 by default
    """

    # Put y_pred and y_true under the same shape
    assert y_pred.shape == y_true.shape, "shapes do not match"

    # We use not_void in case the prediction falls in the void class of the groundtruth
    not_void = ~np.any([y_true == label for label in void_labels], axis=0)

    I = np.zeros(n_classes)
    U = np.zeros(n_classes)

    for i in range(n_classes):
        y_true_i = y_true == i
        y_pred_i = y_pred == i

        I[i] = np.sum(y_true_i & y_pred_i)
        U[i] = np.sum((y_true_i | y_pred_i) & not_void)

    accuracy = np.sum(I) / np.sum(not_void)
    return I, U, accuracy
