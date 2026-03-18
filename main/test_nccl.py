# test_nccl.py
import os
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["NCCL_DEBUG_SUBSYS"] = "ALL"   # 更详细的子系统日志
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

# os.environ["NCCL_P2P_LEVEL"] = "PXB"
os.environ["NCCL_P2P_DISABLE"] = "1"            # 确保 P2P 未完全禁用
# 可选：如果担心 NVLink 干扰，可以显式禁用
# os.environ["NCCL_NVLINK_ENABLE"] = "0"

# 其余代码保持不变
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def init_process(rank, world_size):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    tensor = torch.ones(1).cuda() * rank
    print(f'Rank {rank}: before all_reduce: {tensor.item()}')

    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f'Rank {rank}: after all_reduce: {tensor.item()}')

    dist.destroy_process_group()

if __name__ == '__main__':
    world_size = torch.cuda.device_count()
    mp.spawn(init_process, args=(world_size,), nprocs=world_size, join=True)