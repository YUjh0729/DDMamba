import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn

from nnunetv2.nets.DDMambaNet_2d import get_DDMambaNet_from_plans_2d # 爆红的原因是虚拟环境pip install nnunetv2中没有nets文件夹，跟本地项目无关
from nnunetv2.nets.DDMambaNet_3d import get_DDMambaNet_from_plans_3d

import torch.nn as nn
from thop import profile, clever_format
import torch
from functools import partial
from fvcore.nn import FlopCountAnalysis, flop_count

class nnUNetTrainerDDMambaNet(nnUNetTrainer):
    """
    MambaUNet Encoder + Residual Decoder + Skip Connections
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)

    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if len(configuration_manager.patch_size) == 2:
            print("-----------------2d_model-------------------")
            model = get_DDMambaNet_from_plans_2d(plans_manager, dataset_json, configuration_manager,
                                                 num_input_channels, deep_supervision=enable_deep_supervision)
        elif len(configuration_manager.patch_size) == 3:
            print("-----------------3d_model-------------------")
            model = get_DDMambaNet_from_plans_3d(plans_manager, dataset_json, configuration_manager,
                                                 num_input_channels, deep_supervision=enable_deep_supervision)
        else:
            raise NotImplementedError("Only 2D and 3D models are supported")
        # print("TDMambaNet: {}".format(model))
        # ---------------------yjh----------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # input = torch.randn(1, 1, 320, 320).to(device)
        input = torch.randn(1, 1, 48, 160, 224).to(device)
        model = model.to(device)
        def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_complex=False):
            assert not with_complex
            flops = 9 * B * L * D * N
            if with_D:
                flops += B * D * L
            if with_Z:
                flops += B * D * L
            return flops

        def selective_scan_flop_jit(inputs, outputs, flops_fn=flops_selective_scan_fn):
            # print_jit_input_names(inputs)
            B, D, L = inputs[0].type().sizes()
            N = inputs[2].type().sizes()[1]
            flops = flops_fn(B=B, L=L, D=D, N=N, with_D=True, with_Z=False)
            return flops
        # 定义支持的操作字典
        supported_ops = {
            "prim::PythonOp.SelectiveScanMamba": partial(selective_scan_flop_jit, flops_fn=flops_selective_scan_fn),
        }
        # 计算 FLOPs
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
        print("-----------------------yjh--------------------------")
        # 计算总的 FLOPs
        total_flops = sum(Gflops.values())
        # 转换为 GFLOPs
        total_gflops = total_flops / 1e9
        # 打印结果
        print("Total FLOPs:", total_flops, "FLOPs")
        # print("Total GFLOPs:", total_gflops, "GFLOPs")
        # 计算参数数量
        total_params = sum(p.numel() for p in model.parameters())
        params = clever_format([total_params], "%.3f")
        print("Total parameters:", params)


        return model