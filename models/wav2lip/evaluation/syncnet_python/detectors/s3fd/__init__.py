import os
import time
import numpy as np
import cv2
import torch
from torchvision import transforms
from .nets import S3FDNet
from .box_utils import nms_

PATH_WEIGHT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'sfd_face.pth')
img_mean = np.array([104., 117., 123.])[:, np.newaxis, np.newaxis].astype('float32')


class S3FD():

    def __init__(self, device='cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'

        tstamp = time.time()
        self.device = device

        print('[S3FD] loading with', self.device)
        self.net = S3FDNet(device=self.device).to(self.device)
        state_dict = torch.load(PATH_WEIGHT, map_location=self.device)

        # Remap old-style keys (conv1_1, fc6, etc.) to ModuleList keys (vgg.0, extras.0, etc.)
        vgg_conv_map = {
            'conv1_1': 'vgg.0', 'conv1_2': 'vgg.2',
            'conv2_1': 'vgg.5', 'conv2_2': 'vgg.7',
            'conv3_1': 'vgg.10', 'conv3_2': 'vgg.12', 'conv3_3': 'vgg.14',
            'conv4_1': 'vgg.17', 'conv4_2': 'vgg.19', 'conv4_3': 'vgg.21',
            'conv5_1': 'vgg.24', 'conv5_2': 'vgg.26', 'conv5_3': 'vgg.28',
            'fc6': 'vgg.31', 'fc7': 'vgg.33',
        }
        extras_map = {
            'conv6_1': 'extras.0', 'conv6_2': 'extras.1',
            'conv7_1': 'extras.2', 'conv7_2': 'extras.3',
        }
        norm_map = {
            'conv3_3_norm': 'L2Norm3_3', 'conv4_3_norm': 'L2Norm4_3',
            'conv5_3_norm': 'L2Norm5_3',
        }
        loc_map = {
            'conv3_3_norm_mbox_loc': 'loc.0', 'conv4_3_norm_mbox_loc': 'loc.1',
            'conv5_3_norm_mbox_loc': 'loc.2', 'fc7_mbox_loc': 'loc.3',
            'conv6_2_mbox_loc': 'loc.4', 'conv7_2_mbox_loc': 'loc.5',
        }
        conf_map = {
            'conv3_3_norm_mbox_conf': 'conf.0', 'conv4_3_norm_mbox_conf': 'conf.1',
            'conv5_3_norm_mbox_conf': 'conf.2', 'fc7_mbox_conf': 'conf.3',
            'conv6_2_mbox_conf': 'conf.4', 'conv7_2_mbox_conf': 'conf.5',
        }
        all_map = {}
        for name_map in [vgg_conv_map, extras_map, loc_map, conf_map]:
            for ck, v in name_map.items():
                for suffix in ['weight', 'bias']:
                    all_map[ck + '.' + suffix] = v + '.' + suffix
        for ck, v in norm_map.items():
            all_map[ck + '.weight'] = v + '.weight'

        new_state_dict = {}
        for old_key, val in state_dict.items():
            new_state_dict[all_map.get(old_key, old_key)] = val

        self.net.load_state_dict(new_state_dict)
        self.net.eval()
        print('[S3FD] finished loading (%.4f sec)' % (time.time() - tstamp))
    
    def detect_faces(self, image, conf_th=0.8, scales=[1]):

        w, h = image.shape[1], image.shape[0]

        bboxes = np.empty(shape=(0, 5))

        with torch.no_grad():
            for s in scales:
                scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

                scaled_img = np.swapaxes(scaled_img, 1, 2)
                scaled_img = np.swapaxes(scaled_img, 1, 0)
                scaled_img = scaled_img[[2, 1, 0], :, :]
                scaled_img = scaled_img.astype('float32')
                scaled_img -= img_mean
                scaled_img = scaled_img[[2, 1, 0], :, :]
                x = torch.from_numpy(scaled_img).unsqueeze(0).to(self.device)
                y = self.net(x)

                detections = y.data
                scale = torch.Tensor([w, h, w, h])

                for i in range(detections.size(1)):
                    j = 0
                    while detections[0, i, j, 0] > conf_th:
                        score = detections[0, i, j, 0]
                        pt = (detections[0, i, j, 1:] * scale).cpu().numpy()
                        bbox = (pt[0], pt[1], pt[2], pt[3], score)
                        bboxes = np.vstack((bboxes, bbox))
                        j += 1

            keep = nms_(bboxes, 0.1)
            bboxes = bboxes[keep]

        return bboxes
