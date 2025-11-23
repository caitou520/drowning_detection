import os
import argparse
import json
import mindspore as ms
from mindspore import export, load_checkpoint, load_param_into_net
from model import DrowningDetector  # 导入模型定义
from obs import ObsClient  # 华为云OBS客户端
import modelarts  # ModelArts SDK

# 配置参数
parser = argparse.ArgumentParser(description='云侧模型部署到ModelArts')
parser.add_argument('--model_path', type=str, default='models/best/drowning_detection_best.ckpt', 
                    help='训练好的模型 checkpoint 路径')
parser.add_argument('--obs_path', type=str, default='obs://drowning-detection/model/', 
                    help='模型存储的OBS路径')
parser.add_argument('--service_name', type=str, default='drowning-detection-service', 
                    help='ModelArts推理服务名称')
args = parser.parse_args()

# 初始化OBS客户端（需提前配置华为云AK/SK环境变量）
obs_client = ObsClient(
    access_key_id=os.environ.get('ACCESS_KEY_ID'),
    secret_access_key=os.environ.get('SECRET_ACCESS_KEY'),
    server='obs.cn-north-4.myhuaweicloud.com'  # 北京四区域
)

def export_model():
    """将Checkpoint导出为MindIR格式（ModelArts部署兼容格式）"""
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"模型文件不存在: {args.model_path}")
    
    # 加载模型
    net = DrowningDetector(input_size=128, hidden_size=64, num_classes=3)  # 与model.py一致
    param_dict = load_checkpoint(args.model_path)
    load_param_into_net(net, param_dict)
    
    # 导出MindIR格式
    input_shape = (1, 10, 128)  # 示例输入：(batch_size, 时序长度, 特征维度)
    export(net, ms.Tensor(np.random.randn(*input_shape), ms.float32), file_name='drowning_model', file_format='MINDIR')
    print("模型导出成功: drowning_model.mindir")
    return 'drowning_model.mindir'

def upload_to_obs(local_file):
    """上传模型到OBS（ModelArts需从OBS读取模型）"""
    obs_file = f"{args.obs_path}{local_file}"
    resp = obs_client.putFile(args.obs_path.split('/')[2], obs_file.split(f"{args.obs_path.split('/')[2]}/")[-1], local_file)
    if resp.status < 300:
        print(f"模型上传OBS成功: {obs_file}")
        return obs_file
    else:
        raise Exception(f"OBS上传失败: {resp.errorMessage}")

def deploy_to_modelarts(obs_model_path):
    """通过ModelArts SDK创建推理服务"""
    # 配置推理服务参数
    config = {
        "model_id": "",  # 模型导入后自动生成，需先在ModelArts导入模型
        "service_name": args.service_name,
        "instance_count": 1,
        "instance_type": "ml.c5.large",  # 按需选择实例类型
        "description": "溺水检测云侧推理服务"
    }
    
    # 1. 导入模型到ModelArts
    model_client = modelarts.ModelArtsClient()
    model_resp = model_client.import_model(
        model_name="drowning-model",
        model_version="1.0",
        source_location=obs_model_path,
        framework_type="MINDSPORE",
        framework_version="2.6.0"
    )
    config["model_id"] = model_resp.model_id
    print(f"模型导入ModelArts成功，ID: {config['model_id']}")
    
    # 2. 创建推理服务
    service_resp = model_client.create_service(config)
    if service_resp.status == "CREATING":
        print(f"推理服务创建中，服务ID: {service_resp.service_id}")
        print(f"请访问ModelArts控制台查看进度: https://console.huaweicloud.com/modelarts/")
    return service_resp

if __name__ == "__main__":
    # 执行部署流程：导出模型 -> 上传OBS -> 部署到ModelArts
    mindir_file = export_model()
    obs_path = upload_to_obs(mindir_file)
    deploy_to_modelarts(obs_path)