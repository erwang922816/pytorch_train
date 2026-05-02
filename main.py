from pathlib import Path


def main():
    project_root = Path(__file__).resolve().parent
    print("Fine-grained image retrieval project")
    print(f"Project root: {project_root}")
    print("Train baseline: python train.py --data-root <dataset_path> --model-name resnet50_retrieval")
    print("Train SE model: python train.py --data-root <dataset_path> --model-name resnet50_se")
    print("Train CBAM model: python train.py --data-root <dataset_path> --model-name resnet50_cbam")
    print("Evaluate: python test.py --data-root <dataset_path> --checkpoint <best.pth>")
    print("Visualize: python visualize_retrieval.py --data-root <dataset_path> --checkpoint <best.pth>")


if __name__ == "__main__":
    main()
