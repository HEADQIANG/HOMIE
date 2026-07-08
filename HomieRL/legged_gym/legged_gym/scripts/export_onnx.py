"""
This file is used to transfer a .pt file to a .onnx file
"""
import argparse
import importlib
import torch
import os


DEFAULT_TASK = "g1"
DEFAULT_PT_PATH = ""
DEFAULT_EXPORT_PATH = ""


def make_dummy_input(env_cfg, device='cpu'):
    return torch.randn(1, env_cfg.env.num_observations, device=device)


def export_jit_to_onnx(jit_model, path, dummy_input):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # export jit to onnx
    torch.onnx.export(
        jit_model,                  
        dummy_input,            
        path,                       
        export_params=True,         
        opset_version=11,           
        do_constant_folding=True,   
        input_names=['input'],      
        output_names=['output'],    
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"Exported JIT model to ONNX at: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Export a JIT policy to ONNX.")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Task name used to load env cfg.")
    parser.add_argument("--pt_path", default=DEFAULT_PT_PATH, help="Path to the JIT .pt policy.")
    parser.add_argument("--export_path", default=DEFAULT_EXPORT_PATH, help="Output .onnx path.")
    return parser.parse_args()


def load_env_cfg(task_name):
    importlib.import_module("legged_gym.envs")
    from legged_gym.utils import task_registry

    env_cfg, _ = task_registry.get_cfgs(name=task_name)
    return env_cfg


def main():
    args = parse_args()
    env_cfg = load_env_cfg(args.task)
    jit_model = torch.jit.load(args.pt_path)
    dummy_input = make_dummy_input(env_cfg)

    export_jit_to_onnx(jit_model, args.export_path, dummy_input)


if __name__ == "__main__":
    main()
