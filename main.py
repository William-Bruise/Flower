import os
import random
import argparse
import torch
import numpy as np
import torch.backends.cudnn as cudnn

from pnpflow.utils import load_cfg_from_cfg_file, merge_cfg_from_list
from pnpflow.degradations import *
from pnpflow.dataloaders import DataLoaders
from pnpflow.train_flow_matching import FLOW_MATCHING
from pnpflow.train_denoiser import GRADIENT_STEP_DENOISER
from pnpflow.compute_metric import ComputeMetric
from pnpflow.methods.pnp_flow import PNP_FLOW
from pnpflow.methods.d_flow import D_FLOW
from pnpflow.methods.ot_ode import OT_ODE
from pnpflow.methods.flow_priors import FLOW_PRIORS
from pnpflow.methods.pnp_gs import PROX_PNP
from pnpflow.methods.pnp_diff import PNP_DIFF
from pnpflow.methods.flower import FLOWER
from pnpflow.methods.flower_cov import FLOWER_COV

from pnpflow.utils import gaussian_blur, define_model, load_model
import warnings
warnings.filterwarnings("ignore", module="matplotlib\\..*")

torch.cuda.empty_cache()
#os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
#os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Main')
    cfg = load_cfg_from_cfg_file('./' + 'config/main_config.yaml')
    parser.add_argument('--opts', default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.opts is not None:
        cfg = merge_cfg_from_list(cfg, args.opts)

    dataset_config = cfg.root + \
        'config/dataset_config/{}.yaml'.format(
            cfg.dataset)
    cfg.update(load_cfg_from_cfg_file(dataset_config))

    method_config_file = cfg.root + \
        'config/method_config/{}.yaml'.format(
            cfg.method)
    cfg.update(load_cfg_from_cfg_file(method_config_file))

    if args.opts is not None:
        # override config with command line input
        cfg = merge_cfg_from_list(cfg, args.opts)

    # for all keys in the method config file, create a dictionary {key: value} in the cfg object cfg.dict_cfg_method
    method_cfg = load_cfg_from_cfg_file(method_config_file)
    cfg.dict_cfg_method = {}
    for key in method_cfg.keys():
        cfg.dict_cfg_method[key] = cfg[key]
    return cfg


def main():
    args = parse_args()
    device = args.device # torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cudnn.deterministic = True

    (model, state) = define_model(args)

    if args.train:
        args.batch_size = args.batch_size_train
        print('Training...')
        data_loaders = DataLoaders(
            args.dataset, args.batch_size_train, args.batch_size_train, args=args).load_data()
        if args.model == "ot" or args.model == "flow_indp":
            generative_method = FLOW_MATCHING(model, device, args)
        elif args.model == "gradient_step":
            generative_method = GRADIENT_STEP_DENOISER(model, device, args)
        else:
            raise ValueError(
                "Model not implemented yet: you can choose between 'ot' and 'gradient_step'")
        generative_method.train(data_loaders)
        print('Training done!')

    if args.eval:

        if args.model == "ot" or args.model == "gradient_step":
            model_path = args.root + \
                'model/{}/{}/model_final.pt'.format(
                    args.dataset, args.model)
            load_model(args.model, model, state, download=False,
                       checkpoint_path=model_path, dataset=None,  device=device)
            model.eval()
        
        if args.model == "flow_indp":
            model_path = args.root + \
                'model/{}/{}/model_final_no_ot.pt'.format(
                    args.dataset, 'ot')
            load_model('ot', model, state, download=False,
                       checkpoint_path=model_path, dataset=None,  device=device)
            model.eval()

        elif args.model == "rectified":
            model_path = args.root + 'model/{}/{}/model_final_no_ot.pth'.format(
                args.dataset, args.model)
            load_model(args.model, model, state, download=False,
                       checkpoint_path=model_path, dataset=None, device=device)
            model.eval()

        elif args.model == "diffusion":
            model.eval()

        if args.model == "gradient_step":
            generative_method = GRADIENT_STEP_DENOISER(model, device, args)
        else:
            generative_method = FLOW_MATCHING(model, device, args)

        if args.compute_metrics:
            print('Computing metrics...')
            data_loaders = DataLoaders(args.dataset, 5000, 5000, args=args).load_data()
            metric = ComputeMetric(
                data_loaders, generative_method, device, args)
            metric.compute_metrics(5000)
            print('Computing metrics done!')

        def build_problem(problem_name):
            if problem_name == "denoising":
                sigma_noise = 0.3 if args.noise_type == 'laplace' else 0.2
                return Denoising(), sigma_noise
            if problem_name == "inpainting":
                sigma_noise = 0.3 if args.noise_type == 'laplace' else 0.05
                half_size_mask = 20 if args.dim_image == 128 else 40
                return BoxInpainting(half_size_mask), sigma_noise
            if problem_name == "paintbrush_inpainting":
                sigma_noise = 0.3 if args.noise_type == 'laplace' else 0.05
                return PaintbrushInpainting(), sigma_noise
            if problem_name == "random_inpainting":
                sigma_noise = 0.3 if args.noise_type == 'laplace' else 0.01
                return RandomInpainting(0.7), sigma_noise
            if problem_name == "superresolution":
                sf = 2 if args.dim_image == 128 else 4
                print(f'Superresolution with scale factor {sf}')
                sigma_noise = 0.3 if args.noise_type == 'laplace' else 0.05
                return Superresolution(sf, args.dim_image), sigma_noise
            if problem_name == "gaussian_deblurring_FFT":
                sigma_blur = 1.0 if args.dim_image == 128 else 3.0
                sigma_noise = 0.3 if args.noise_type == 'laplace' else 0.05
                return GaussianDeblurring(
                    sigma_blur, 61, "fft", args.num_channels, args.dim_image, device), sigma_noise
            raise ValueError(f"Unsupported problem: {problem_name}")

        if args.problem == 'all':
            problems = [
                "denoising",
                "inpainting",
                "paintbrush_inpainting",
                "random_inpainting",
                "superresolution",
                "gaussian_deblurring_FFT",
            ]
        else:
            problems = [args.problem]

        data_loaders = DataLoaders(
            args.dataset, args.batch_size_ip, args.batch_size_ip, args=args).load_data()

        if args.method == 'pnp_flow':
            method = PNP_FLOW(model, device, args)
        elif args.method == 'flower':
            method = FLOWER(model, device, args)
        elif args.method == 'flower_cov':
            method = FLOWER_COV(model, device, args)
        elif args.method == 'd_flow':
            method = D_FLOW(model, device, args)
        elif args.method == 'ot_ode':
            method = OT_ODE(model, device, args)
        elif args.method == 'flow_priors':
            method = FLOW_PRIORS(model, device, args)
        elif args.method == 'pnp_gs':
            method = PROX_PNP(generative_method, device, args)
        elif args.method == 'pnp_diff':
            method = PNP_DIFF(model, device, args)
        else:
            raise ValueError("The method your entered does not exist")

        for problem_name in problems:
            args.problem = problem_name
            degradation, sigma_noise = build_problem(problem_name)
            print('Solving the {} inverse problem with the method {}...'.format(
                args.problem, args.method))
            print('sigma_noise', sigma_noise)

            if args.noise_type == 'laplace':
                args.save_path = os.path.join(
                    args.root, 'results_laplace', args.dataset, args.model, args.problem, args.method, args.eval_split)
            elif args.noise_type == 'gaussian':
                args.save_path = os.path.join(
                    args.root, 'results', args.dataset, args.model, args.problem, args.method, args.eval_split)

            os.makedirs(args.save_path, exist_ok=True)
            method.run_method(data_loaders, degradation, sigma_noise)


if __name__ == "__main__":
    main()
