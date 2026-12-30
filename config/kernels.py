# Method configurations. The projection width w defaults to eta (wide stride); w=0 is a valid (narrow) setting.
QGK_STATIC = lambda eta, w=None:{
    'kernel': 'QGK',
    'kernel_kwargs': { 'eta': eta, 'projection': w if w is not None else eta },
    'train_kwargs': { 'epochs': 0 },
}


QGK = lambda eta, epochs=1000, groups=None, hidden_dims=[], w=None: {
  'kernel': 'QGK',
  'kernel_kwargs': {
    'eta': eta,
    'groups': groups,
    'hidden_dims': hidden_dims,
    'optimizer': 'Adam', 
    'projection': w if w is not None else eta,
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}


QEK = lambda eta, epochs=1000, reupload=1: {
  'kernel': 'QEK',
  'kernel_kwargs': {
    'eta': eta,
    'reupload': reupload,
    'optimizer': 'Adam', 
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}

NQE = lambda eta, epochs=1000, hidden_dims=[8,8], nearest_neighbor=False: {
  'kernel': 'NQE',
  'kernel_kwargs': {
    'eta': eta,
    'nearest_neighbor': nearest_neighbor,
    'hidden_dims': hidden_dims,
    'optimizer': 'Adam', 
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}

HEE = lambda eta, epochs=0, layers=2, hidden_dims=[]: {
  'kernel': 'HEE',
  'kernel_kwargs': {
    'eta': eta,
    'layers': layers,
    'hidden_dims': hidden_dims,
    **({ 'optimizer': 'Adam' } if epochs > 0 else {}),
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}


PQK = lambda eta, epochs=0, n_trotter=10, hidden_dims=[]: {
  'kernel': 'PQK',
  'kernel_kwargs': {
    'eta': eta,
    'n_trotter': n_trotter,
    # 'hidden_dims': hidden_dims,
    **({ 'optimizer': 'Adam' } if epochs > 0 else {}),
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}


RBF = lambda epochs=0, hidden_dims=[], compression=1.0, lr=0.01: {
  'kernel': 'RBF',
  'kernel_kwargs': {
    'hidden_dims': hidden_dims,
    'compression': compression,
    'lr': lr,
    **({ 'optimizer': 'Adam' } if epochs > 0 else {}),
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}

LIN = lambda epochs=0, hidden_dims=[], compression=1.0, lr=0.01: {
  'kernel': 'Linear',
  'kernel_kwargs': {
    'hidden_dims': hidden_dims,
    'compression': compression,
    'lr': lr,
    **({ 'optimizer': 'Adam' } if epochs > 0 else {}),
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}

BASELINE = lambda epochs=1000, hidden_dims=[], num_classes=2, lr=0.01: {
  'kernel': 'Baseline',
  'kernel_kwargs': {
    'hidden_dims': hidden_dims,
    'num_classes': num_classes,
    'optimizer': 'Adam',
    'lr': lr,
  },
  'train_kwargs': {
    'epochs': epochs, 
    'batch_size': None
  }
}
