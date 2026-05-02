from model.resnet import ResNetRetrievalModel


model_dict = {
    "resnet50_retrieval": lambda num_classes, embedding_dim, pretrained, freeze_backbone=False: ResNetRetrievalModel(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        attention_type=None,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ),
    "resnet50_se": lambda num_classes, embedding_dim, pretrained, freeze_backbone=False: ResNetRetrievalModel(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        attention_type="se",
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ),
    "resnet50_cbam": lambda num_classes, embedding_dim, pretrained, freeze_backbone=False: ResNetRetrievalModel(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        attention_type="cbam",
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ),
}


def create_model(model_name, num_classes, embedding_dim=512, pretrained=True, freeze_backbone=False):
    return model_dict[model_name](
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
