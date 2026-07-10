def load_yaml_to_dict(fileName):
    import yaml
    try:
        with open(fileName, 'r') as f:
            file_content = yaml.safe_load(f)
            return file_content
    except:
        raise "load yaml file error"


def load_json_to_dict(fileName):
    import json
    try:
        with open(fileName, 'r') as file:
            file_content = json.load(file)
        return file_content
    except:
        raise "load json file error"


def load_file_to_dict(fileName):
    if fileName.lower().endswith(('.yaml', '.yml')):
        return load_yaml_to_dict(fileName)
    elif fileName.lower().endswith(('.json')):
        return load_json_to_dict(fileName)
    raise f"load {fileName} error"


# 将数据转换为对象
class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


def dict_to_attr_dict(d):
    if isinstance(d, dict):
        return AttrDict({k: dict_to_attr_dict(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_attr_dict(x) for x in d]
    else:
        return d


def getConfig(fileName, postfix=None):
    if postfix == 'yaml':
        config = load_yaml_to_dict(fileName)
    elif postfix == 'json':
        config = load_json_to_dict(fileName)
    if postfix is None:
        config = load_file_to_dict(fileName)

    return dict_to_attr_dict(config)


if __name__ == "__main__":
    # 访问数据
    file_name = './config.yaml'
    a = getConfig(file_name)


    def pf(**kwargs):
        for k, v in kwargs.items():
            print(f"{k}: {v}")


    pf(**a.HRMixIL.transformer)
