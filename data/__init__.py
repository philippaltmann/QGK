import torch as th
from sklearn.datasets import make_moons as moons, make_circles as circles
from sklearn.model_selection import train_test_split
from .bank import make_bank as bank
from .mnist import make_mnist as mnist
from .cifar import make_cifar_features as cifar_features

make = lambda f, test_size=0.2, **kwargs: [th.tensor(d) for d in train_test_split(*f(**kwargs), test_size=test_size)]
