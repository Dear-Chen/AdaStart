import os
import random


class DatasetFileManage:
    def __init__(self, path, prefix="episode_", postfix=".hdf5", create=False):
        self.path = path
        self.prefix = prefix
        self.postfix = postfix

        if create:
            os.makedirs(self.path, exist_ok=True)
            print(f'Created dataset path: {self.path}')

        self.refreshList()

    def refreshList(self):
        """
        刷新文件夹下面的文件
        """
        l = os.listdir(self.path)
        self.fileList = [i for i in l if i.startswith(self.prefix) and i.endswith(self.postfix)]

    def getFileList(self):
        return self.fileList

    def getFilePathList(self):
        return [os.path.join(self.path, i) for i in self.fileList]

    def renameByCount(self):
        """
        重命名文件，按照序号排列好
        :return:
        """
        old_fileList = self.getFileList().copy()
        new_fileList = []
        absence_fileList = []
        for i in range(self.number):
            file_name = f"{self.prefix}{i}{self.postfix}"
            if os.path.isfile(os.path.join(self.path, file_name)):
                new_fileList.append(file_name)
                old_fileList.remove(file_name)
            else:
                absence_fileList.append(file_name)

        for absence, old in zip(absence_fileList, old_fileList):
            absence = os.path.join(self.path, absence)
            old = os.path.join(self.path, old)
            print(f"renaming {old} to {absence}")
            os.rename(old, absence)

        self.refreshList()

    @property
    def number(self):
        return len(self.fileList)

    def getFileNum(self):
        return self.number

    def getNextFileName(self):
        """
        会自动补上中间空缺的文件
        :return: file_path_name, file_name
        """
        for i in range(self.number):
            file_name = f"{self.prefix}{i}{self.postfix}"
            if file_name not in self.fileList:
                return os.path.join(self.path, file_name)

        file_name = f"{self.prefix}{self.number}{self.postfix}"
        return os.path.join(self.path, file_name), file_name

    def getRandomFileName(self):
        """
        随机选一个文件
        :return: file_path_name, file_name
        """
        if self.number == 0:
            return None, None

        index = random.randint(0, self.number)
        file_name = f"{self.prefix}{index}{self.postfix}"
        return os.path.join(self.path, file_name), file_name

    def deleteFile(self, index):
        """
        删除文件
        :param index:
        :return: True or False
        """

        file_name = f"{self.prefix}{index}{self.postfix}"
        file_name_path = os.path.join(self.path, file_name)
        if os.path.isfile(file_name_path):
            os.remove(file_name_path)
        else:
            return False
        self.refreshList()
        return True


if __name__ == "__main__":
    data = DatasetFileManage(path='./Record')
    data.renameByCount()
    print(data.getNextFileName())
    print(data.getFilePathList())
