from PyQt5.QtCore import QObject, pyqtSignal


class CurrentData(QObject):
    type_changed = pyqtSignal(object)
    prosthesis_changed = pyqtSignal(object)
    size_changed = pyqtSignal(object)

    def __init__(self, patient=None, prosthesis=None, type=None):
        super().__init__()
        self.patient = patient
        self.prosthesis = prosthesis
        self.type = type
        self.pred = None
        self.size = None

    def get_patient(self):
        return self.patient

    def get_prosthesis(self):
        return self.prosthesis

    def get_type(self):
        return self.type

    def set_patient(self, patient):
        self.patient = patient

    def set_prosthesis(self, prosthesis):
        self.prosthesis = prosthesis
        self.prosthesis_changed.emit(prosthesis)

    def set_type(self, type):
        self.type = type
        self.type_changed.emit(type)

    def set_pred(self, pred):
        self.pred = pred

    def get_pred(self):
        return self.pred

    def get_size(self):
        return self.size

    def set_size(self, size):
        self.size = size
        self.size_changed.emit(size)
