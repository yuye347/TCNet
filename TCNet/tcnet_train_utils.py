import torch
import torch.nn.functional as F


def split_modal_features(global_features, local_features=None):
    batch_size = global_features.size(0) // 3
    modal_features = {
        'batch_size': batch_size,
        'rgb1': global_features[0:batch_size, :],
        'rgb2': global_features[batch_size:2 * batch_size, :],
        'ir': global_features[2 * batch_size:, :],
        'local_rgb1': None,
        'local_rgb2': None,
        'local_ir': None,
    }
    if local_features is not None:
        modal_features['local_rgb1'] = local_features[0:batch_size]
        modal_features['local_rgb2'] = local_features[batch_size:2 * batch_size]
        modal_features['local_ir'] = local_features[2 * batch_size:]
    return modal_features


def split_triplet_tensor(tensor, batch_size):
    return tensor[0:batch_size], tensor[batch_size:2 * batch_size], tensor[2 * batch_size:]


def compute_cross_modal_consistency(modal_features):
    rgb1_norm = F.normalize(modal_features['rgb1'], dim=1)
    rgb2_norm = F.normalize(modal_features['rgb2'], dim=1)
    ir_norm = F.normalize(modal_features['ir'], dim=1)
    consistency = (rgb1_norm * ir_norm).sum(dim=1)
    consistency += (rgb2_norm * ir_norm).sum(dim=1)
    consistency += (rgb1_norm * rgb2_norm).sum(dim=1)
    return (consistency / 3.0 + 1.0) / 2.0


def compute_label_assignment_and_weights(args, logits, labels, sample_prob, modal_features):
    if args.id_loss == 'weighted_ce':
        return labels, sample_prob.detch()

    if args.id_loss == 'dcal':
        with torch.no_grad():
            class_prob = torch.softmax(logits, dim=1)
            confidence, pseudo_labels = class_prob.max(dim=1)
            consistency = compute_cross_modal_consistency(modal_features)
            consistency_all = torch.cat((consistency, consistency, consistency), dim=0)
            sample_weights = torch.sigmoid(args.dcal_alpha * (confidence - args.dcal_conf_thr))
            sample_weights = sample_weights * torch.sigmoid(args.dcal_alpha * (consistency_all - args.dcal_sim_thr))
            trusted_mask = (confidence > args.dcal_conf_thr) & (consistency_all > args.dcal_sim_thr)

        assigned_labels = labels.clone()
        assigned_labels[trusted_mask] = pseudo_labels[trusted_mask]
        return assigned_labels, sample_weights.detch()

    return labels, torch.ones_like(labels, dtype=modal_features['rgb1'].dtype, device=labels.device)


def compute_id_classification_loss(args, logits, labels, sample_prob, criterion_id, criterion_ce, assigned_labels, sample_weights):
    if args.id_loss == 'weighted_ce':
        ce_loss = criterion_ce(logits, labels)
        return (sample_weights * ce_loss).sum() / (sample_weights.sum() + 1e-12)

    if args.id_loss == 'dcal':
        ce_loss = criterion_ce(logits, assigned_labels)
        return (sample_weights * ce_loss).sum() / (sample_weights.sum() + 1e-12)

    return criterion_id(logits, labels)


def compute_glpr_alignment_loss(epoch, args, modal_features, assigned_labels, sample_weights, prototype_memory, criterion_l1):
    device = modal_features['rgb1'].device
    zero = torch.zeros(1, device=device)
    if epoch < 1 or args.glpr_w <= 0:
        return zero, zero

    batch_size = modal_features['batch_size']
    label_rgb1, label_rgb2, label_ir = split_triplet_tensor(assigned_labels, batch_size)
    weight_rgb1, weight_rgb2, weight_ir = split_triplet_tensor(sample_weights, batch_size)

    rgb_loss = torch.zeros(1, device=device)
    ir_loss = torch.zeros(1, device=device)
    global_prototypes = prototype_memory['global']
    local_prototypes = prototype_memory['local']

    for sample_idx in range(batch_size):
        rgb_id_1 = label_rgb1[sample_idx]
        rgb_id_2 = label_rgb2[sample_idx]
        ir_id = label_ir[sample_idx]

        rgb_loss += (
            criterion_l1(modal_features['rgb1'][sample_idx], global_prototypes['rgb1'][rgb_id_1].detch()) * weight_rgb1[sample_idx]
            + criterion_l1(modal_features['rgb2'][sample_idx], global_prototypes['rgb2'][rgb_id_2].detch()) * weight_rgb2[sample_idx]
        ) / 2.0
        ir_loss += criterion_l1(modal_features['ir'][sample_idx], global_prototypes['ir'][ir_id].detch()) * weight_ir[sample_idx]

        if modal_features['local_rgb1'] is not None:
            rgb_loss += (
                criterion_l1(modal_features['local_rgb1'][sample_idx], local_prototypes['rgb1'][rgb_id_1].detch()) * weight_rgb1[sample_idx]
                + criterion_l1(modal_features['local_rgb2'][sample_idx], local_prototypes['rgb2'][rgb_id_2].detch()) * weight_rgb2[sample_idx]
            ) / 2.0
            ir_loss += criterion_l1(modal_features['local_ir'][sample_idx], local_prototypes['ir'][ir_id].detch()) * weight_ir[sample_idx]

    scale = args.glpr_w / batch_size
    return rgb_loss * scale, ir_loss * scale


def compute_cmm_pair_loss(epoch, args, modal_features):
    device = modal_features['rgb1'].device
    zero = torch.zeros(1, device=device)
    if args.cmm_w <= 0 or epoch < args.cmm_start_epoch:
        return zero, zero

    rgb1_norm = F.normalize(modal_features['rgb1'], dim=1)
    rgb2_norm = F.normalize(modal_features['rgb2'], dim=1)
    ir_norm = F.normalize(modal_features['ir'], dim=1)

    sim_rgb1_ir = (rgb1_norm * ir_norm).sum(dim=1)
    sim_rgb2_ir = (rgb2_norm * ir_norm).sum(dim=1)
    sim_rgb1_ir_mapped = (sim_rgb1_ir + 1.0) / 2.0
    sim_rgb2_ir_mapped = (sim_rgb2_ir + 1.0) / 2.0
    weight_rgb1 = torch.sigmoid(args.cmm_beta * (sim_rgb1_ir_mapped - args.cmm_sim_thr)).detch()
    weight_rgb2 = torch.sigmoid(args.cmm_beta * (sim_rgb2_ir_mapped - args.cmm_sim_thr)).detch()

    rgb_loss = (weight_rgb1 * (1.0 - sim_rgb1_ir) + weight_rgb2 * (1.0 - sim_rgb2_ir)).mean() / 2.0
    if modal_features['local_rgb1'] is not None:
        local_rgb1_norm = F.normalize(modal_features['local_rgb1'], dim=2)
        local_rgb2_norm = F.normalize(modal_features['local_rgb2'], dim=2)
        local_ir_norm = F.normalize(modal_features['local_ir'], dim=2)
        sim_local_1 = (local_rgb1_norm * local_ir_norm).sum(dim=2).mean(dim=1)
        sim_local_2 = (local_rgb2_norm * local_ir_norm).sum(dim=2).mean(dim=1)
        rgb_loss = rgb_loss + (weight_rgb1 * (1.0 - sim_local_1) + weight_rgb2 * (1.0 - sim_local_2)).mean() / 2.0

    rgb_loss = rgb_loss * args.cmm_w
    return rgb_loss, rgb_loss


def compute_cmm_distribution_loss(epoch, args, cmm_distribution, modal_features, rgb_labels, ir_labels):
    device = modal_features['rgb1'].device
    zero = torch.zeros(1, device=device)
    if args.cmm_dist_w <= 0 or epoch < 15:
        return zero, zero

    rgb_loss_1 = torch.zeros(1, device=device)
    rgb_loss_2 = torch.zeros(1, device=device)
    ir_loss_1 = torch.zeros(1, device=device)
    ir_loss_2 = torch.zeros(1, device=device)
    unique_ids = torch.unique(rgb_labels)

    for identity in unique_ids:
        rgb_mask = rgb_labels == identity
        ir_mask = ir_labels == identity
        rgb_loss_1 += cmm_distribution(modal_features['rgb1'][rgb_mask], modal_features['ir'][ir_mask].detch())
        rgb_loss_2 += cmm_distribution(modal_features['rgb2'][rgb_mask], modal_features['ir'][ir_mask].detch())
        ir_loss_1 += cmm_distribution(modal_features['ir'][ir_mask], modal_features['rgb1'][rgb_mask].detch())
        ir_loss_2 += cmm_distribution(modal_features['ir'][ir_mask], modal_features['rgb2'][rgb_mask].detch())

    rgb_loss = ((rgb_loss_1 + rgb_loss_2) / len(unique_ids)) * args.cmm_dist_w
    ir_loss = ((ir_loss_1 + ir_loss_2) / len(unique_ids)) * args.cmm_dist_w
    return rgb_loss, ir_loss


def build_prototype_memory(num_classes, part_num, feature_dim, device):
    local_memory = None
    if part_num and part_num > 0:
        local_memory = {
            'rgb1': torch.zeros(num_classes, part_num, feature_dim, device=device),
            'rgb2': torch.zeros(num_classes, part_num, feature_dim, device=device),
            'ir': torch.zeros(num_classes, part_num, feature_dim, device=device),
        }

    return {
        'global': {
            'rgb1': torch.zeros(num_classes, feature_dim, device=device),
            'rgb2': torch.zeros(num_classes, feature_dim, device=device),
            'ir': torch.zeros(num_classes, feature_dim, device=device),
        },
        'local': local_memory,
    }


def refresh_prototype_memory(trainloader, net, args, prototype_memory, num_classes):
    device = prototype_memory['global']['rgb1'].device
    feature_dim = prototype_memory['global']['rgb1'].size(1)
    local_memory = prototype_memory['local']
    part_num = 0 if local_memory is None else local_memory['rgb1'].size(1)

    global_sums = {
        'rgb1': torch.zeros(num_classes, feature_dim, device=device),
        'rgb2': torch.zeros(num_classes, feature_dim, device=device),
        'ir': torch.zeros(num_classes, feature_dim, device=device),
    }
    local_sums = None
    if local_memory is not None:
        local_sums = {
            'rgb1': torch.zeros(num_classes, part_num, feature_dim, device=device),
            'rgb2': torch.zeros(num_classes, part_num, feature_dim, device=device),
            'ir': torch.zeros(num_classes, part_num, feature_dim, device=device),
        }
    prototype_counts = {
        'rgb1': torch.zeros(num_classes, device=device),
        'rgb2': torch.zeros(num_classes, device=device),
        'ir': torch.zeros(num_classes, device=device),
    }

    for _, (input_rgb_1, input_rgb_2, input_ir, label_rgb, label_ir, _, _, prob_rgb_1, prob_rgb_2, prob_ir) in enumerate(trainloader):
        stcked_labels = torch.cat((label_rgb, label_rgb, label_ir), dim=0).to(device)
        stcked_rgb = torch.cat((input_rgb_1, input_rgb_2), dim=0).to(device)
        input_ir = input_ir.to(device)
        sample_prob = torch.cat((prob_rgb_1, prob_rgb_2, prob_ir), dim=0).to(device)

        with torch.no_grad():
            global_features, logits, local_features = net(stcked_rgb, input_ir)
            modal_features = split_modal_features(global_features, local_features)
            assigned_labels, sample_weights = compute_label_assignment_and_weights(
                args, logits, stcked_labels, sample_prob, modal_features
            )
            label_rgb1, label_rgb2, label_ir = split_triplet_tensor(assigned_labels, modal_features['batch_size'])
            weight_rgb1, weight_rgb2, weight_ir = split_triplet_tensor(sample_weights, modal_features['batch_size'])

            for sample_idx in range(modal_features['batch_size']):
                rgb_id_1 = label_rgb1[sample_idx]
                rgb_id_2 = label_rgb2[sample_idx]
                ir_id = label_ir[sample_idx]

                global_sums['rgb1'][rgb_id_1] += modal_features['rgb1'][sample_idx] * weight_rgb1[sample_idx]
                global_sums['rgb2'][rgb_id_2] += modal_features['rgb2'][sample_idx] * weight_rgb2[sample_idx]
                global_sums['ir'][ir_id] += modal_features['ir'][sample_idx] * weight_ir[sample_idx]

                if local_sums is not None:
                    local_sums['rgb1'][rgb_id_1] += modal_features['local_rgb1'][sample_idx] * weight_rgb1[sample_idx]
                    local_sums['rgb2'][rgb_id_2] += modal_features['local_rgb2'][sample_idx] * weight_rgb2[sample_idx]
                    local_sums['ir'][ir_id] += modal_features['local_ir'][sample_idx] * weight_ir[sample_idx]

                prototype_counts['rgb1'][rgb_id_1] += weight_rgb1[sample_idx]
                prototype_counts['rgb2'][rgb_id_2] += weight_rgb2[sample_idx]
                prototype_counts['ir'][ir_id] += weight_ir[sample_idx]

    for modality in ('rgb1', 'rgb2', 'ir'):
        valid_mask = prototype_counts[modality] > 0
        prototype_memory['global'][modality][valid_mask] = global_sums[modality][valid_mask] / prototype_counts[modality][valid_mask].unsqueeze(1)
        if local_sums is not None:
            prototype_memory['local'][modality][valid_mask] = local_sums[modality][valid_mask] / prototype_counts[modality][valid_mask].view(-1, 1, 1)

    return prototype_memory
