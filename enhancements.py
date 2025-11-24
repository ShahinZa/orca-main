"""
Enhanced ORCA - Centralized Enhancement Management System

This module implements 4 enhancements that activate in the last 10% of training:
1. Ultra-minimal confidence weighting (±2%)
2. Temperature scaling (T=1.05, fixed)
3. Safe class balancing (without replacement)
4. Energy-based detection for novel class discovery

Design Principles:
- Single Responsibility: Each enhancement is a separate class
- Open/Closed: Easy to add new enhancements without modifying existing code
- Liskov Substitution: All enhancements follow the same interface
- Interface Segregation: Clean, minimal interfaces
- Dependency Inversion: Depends on abstractions, not concrete implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


# ============================================================================
# ENHANCEMENT INTERFACE (Abstract Base)
# ============================================================================

class Enhancement(ABC):
    """
    Base class for all enhancements.
    Each enhancement must implement activate() and should_activate().
    """

    def __init__(self, name: str, activation_epoch: int):
        self.name = name
        self.activation_epoch = activation_epoch
        self.is_active = False
        self.activation_count = 0

    @abstractmethod
    def should_activate(self, epoch: int) -> bool:
        """Check if this enhancement should activate at given epoch."""
        pass

    @abstractmethod
    def activate(self, **kwargs) -> Any:
        """Activate the enhancement and return any necessary objects/values."""
        pass

    def reset(self):
        """Reset enhancement state (useful for testing)."""
        self.is_active = False
        self.activation_count = 0


# ============================================================================
# ENHANCEMENT 1: Ultra-Minimal Confidence Weighting
# ============================================================================

class ConfidenceWeighting(Enhancement):
    """
    Applies ultra-minimal confidence weighting to unlabeled samples.
    Weight range: 0.98-1.02 (±2% variation only)

    This is applied during loss calculation in the training loop.
    """

    def __init__(self, activation_epoch: int, min_weight: float = 0.98, max_weight: float = 1.02):
        super().__init__("Confidence Weighting", activation_epoch)
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.weight_range = max_weight - min_weight

    def should_activate(self, epoch: int) -> bool:
        """Activate at enhancement_epoch and stay active."""
        return epoch >= self.activation_epoch

    def activate(self, **kwargs) -> Dict[str, Any]:
        """
        Returns configuration for confidence weighting.
        Actual weighting is applied in training loop.
        """
        if not self.is_active:
            self.is_active = True
            self.activation_count += 1
            print(f'  ✅ {self.name}: ACTIVATED (weights: {self.min_weight:.2f}-{self.max_weight:.2f})')

        return {
            'min_weight': self.min_weight,
            'max_weight': self.max_weight,
            'weight_range': self.weight_range
        }

    def compute_weights(self, confidences: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Compute confidence-based weights for unlabeled samples.

        Args:
            confidences: Max confidence scores for unlabeled samples [batch_size]
            device: torch device

        Returns:
            weights: Tensor of weights in range [min_weight, max_weight]
        """
        weights = self.min_weight + self.weight_range * confidences
        return weights.to(device)


# ============================================================================
# ENHANCEMENT 2: Temperature Scaling
# ============================================================================

class TemperatureScaling(nn.Module, Enhancement):
    """
    Temperature scaling module for better calibration.
    Uses FIXED temperature (no learning) for stability.
    """

    def __init__(self, activation_epoch: int, init_temp: float = 1.05, fixed: bool = True):
        nn.Module.__init__(self)
        Enhancement.__init__(self, "Temperature Scaling", activation_epoch)
        self.temperature = nn.Parameter(torch.ones(1) * init_temp)
        self.temperature.requires_grad = not fixed
        self.fixed = fixed
        self.init_temp = init_temp

    def should_activate(self, epoch: int) -> bool:
        """Activate exactly at enhancement_epoch."""
        return epoch == self.activation_epoch

    def activate(self, **kwargs) -> 'TemperatureScaling':
        """Create and return the temperature scaler."""
        if not self.is_active:
            self.is_active = True
            self.activation_count += 1
            mode = "FIXED" if self.fixed else "LEARNABLE"
            print(f'  ✅ {self.name}: ACTIVATED (T={self.init_temp}, {mode})')
        return self

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling to logits.

        Args:
            logits: Model output logits [batch_size, num_classes]

        Returns:
            Calibrated probabilities [batch_size, num_classes]
        """
        return F.softmax(logits / self.temperature, dim=1)


# ============================================================================
# ENHANCEMENT 3: Safe Class Balancing (No Replacement)
# ============================================================================

class SafeClassBalancing(Enhancement):
    """
    Safe class-balanced sampling WITHOUT replacement.
    Uses stratified sampling to ensure balanced representation.
    Activates ONLY ONCE at epoch 180 for maximum safety.
    """

    def __init__(self, activation_epoch: int, update_interval: int = 999):
        super().__init__("Safe Class Balancing", activation_epoch)
        self.update_interval = update_interval  # Default 999 = never update again
        self.current_sampler = None
        self.has_been_activated = False

    def should_activate(self, epoch: int) -> bool:
        """Activate ONLY ONCE at enhancement_epoch (epoch 180)."""
        # Re-enabled for 200-epoch run where conditions are favorable:
        # - Learning rate is 0.01x (reduces instability)
        # - Pseudo-labels are ~89% accurate (vs ~79% in 20-epoch test)
        # - 20 epochs to benefit (vs only 2 in short test)
        return epoch == self.activation_epoch and not self.has_been_activated

    def activate(self, pseudo_labels: np.ndarray, **kwargs) -> 'SafeClassBalancedSampler':
        """
        Create a safe class-balanced sampler.

        Args:
            pseudo_labels: Array of pseudo-labels for all samples

        Returns:
            SafeClassBalancedSampler instance
        """
        if not self.is_active:
            self.is_active = True
            self.has_been_activated = True  # Mark as activated
            print(f'  ✅ {self.name}: ACTIVATED (ONE-TIME at epoch {self.activation_epoch})')
            print(f'      Will NOT update again (stays active for epochs {self.activation_epoch}-200)')

        self.activation_count += 1
        self.current_sampler = SafeClassBalancedSampler(pseudo_labels)

        # Log class distribution
        unique, counts = np.unique(pseudo_labels, return_counts=True)
        print(f'      Class distribution: {dict(zip(unique.tolist(), counts.tolist()))}')

        return self.current_sampler


class SafeClassBalancedSampler(torch.utils.data.Sampler):
    """
    SAFE class-balanced sampler that uses stratified sampling WITHOUT replacement.
    Each sample appears AT MOST once per epoch.
    """

    def __init__(self, pseudo_labels: np.ndarray):
        self.pseudo_labels = np.array(pseudo_labels)
        self.num_samples = len(pseudo_labels)

        # Group indices by class
        self.class_indices = {}
        unique_labels = np.unique(self.pseudo_labels)
        for label in unique_labels:
            self.class_indices[label] = np.where(self.pseudo_labels == label)[0]

        # Calculate target samples per class for balanced sampling
        self.num_classes = len(unique_labels)
        self.samples_per_class = self.num_samples // self.num_classes

    def __iter__(self):
        """
        Generate balanced indices WITHOUT replacement.
        Strategy: Sample equally from each class, then fill remaining with random samples.
        """
        indices = []
        used_indices = set()

        # Phase 1: Sample equally from each class (stratified)
        for label, class_idx in self.class_indices.items():
            # Shuffle class indices (create a copy to avoid in-place modification)
            shuffled_idx = class_idx.copy()
            np.random.shuffle(shuffled_idx)

            # Take up to samples_per_class from this class
            n_to_take = min(len(shuffled_idx), self.samples_per_class)
            selected = shuffled_idx[:n_to_take]

            indices.extend(selected.tolist())
            used_indices.update(selected.tolist())

        # Phase 2: Fill remaining slots with unused samples (if any)
        remaining = self.num_samples - len(indices)
        if remaining > 0:
            unused = [i for i in range(self.num_samples) if i not in used_indices]
            if len(unused) > 0:
                # Sample from unused indices
                n_to_add = min(remaining, len(unused))
                additional = np.random.choice(unused, size=n_to_add, replace=False)
                indices.extend(additional.tolist())

        # Shuffle final indices
        np.random.shuffle(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples


# ============================================================================
# ENHANCEMENT 4: Energy-Based Detection
# ============================================================================

class EnergyBasedDetection(Enhancement):
    """
    Energy-based out-of-distribution detection for novel class discovery.
    E(x) = -log Σ_c exp(f_c(x))

    Lower energy = more likely to be in-distribution (seen class)
    Higher energy = more likely to be out-of-distribution (novel class)
    """

    def __init__(self, activation_epoch: int, energy_threshold: float = 0.5):
        super().__init__("Energy-Based Detection", activation_epoch)
        self.energy_threshold = energy_threshold
        self.energy_stats = {'min': float('inf'), 'max': float('-inf'), 'mean': 0.0}

    def should_activate(self, epoch: int) -> bool:
        """Activate at enhancement_epoch and stay active."""
        return epoch >= self.activation_epoch

    def activate(self, **kwargs) -> Dict[str, Any]:
        """Activate energy-based detection."""
        if not self.is_active:
            self.is_active = True
            self.activation_count += 1
            print(f'  ✅ {self.name}: ACTIVATED (threshold={self.energy_threshold})')

        return {
            'threshold': self.energy_threshold,
            'stats': self.energy_stats
        }

    def compute_energy(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute energy scores for samples.

        Args:
            logits: Model output logits [batch_size, num_classes]

        Returns:
            energy: Energy scores [batch_size] (lower = more confident)
        """
        # E(x) = -log Σ_c exp(f_c(x))
        energy = -torch.logsumexp(logits, dim=1)

        # Update statistics (for monitoring)
        with torch.no_grad():
            self.energy_stats['min'] = min(self.energy_stats['min'], energy.min().item())
            self.energy_stats['max'] = max(self.energy_stats['max'], energy.max().item())
            self.energy_stats['mean'] = energy.mean().item()

        return energy

    def get_novel_mask(self, logits: torch.Tensor, adaptive_threshold: bool = True) -> torch.Tensor:
        """
        Get binary mask indicating which samples are likely novel classes.

        Args:
            logits: Model output logits [batch_size, num_classes]
            adaptive_threshold: If True, use adaptive threshold based on energy distribution

        Returns:
            mask: Boolean tensor [batch_size] (True = likely novel class)
        """
        energy = self.compute_energy(logits)

        if adaptive_threshold and self.energy_stats['mean'] > 0:
            # Use mean energy as threshold
            threshold = self.energy_stats['mean']
        else:
            threshold = self.energy_threshold

        # Higher energy = more likely to be novel
        return energy > threshold


# ============================================================================
# ENHANCEMENT MANAGER (Single Point of Control)
# ============================================================================

class EnhancementManager:
    """
    Centralized manager for all enhancements.
    Single Responsibility: Coordinate activation of all enhancements.
    """

    def __init__(self, total_epochs: int, activation_percentage: float = 0.9):
        self.total_epochs = total_epochs
        self.activation_epoch = int(total_epochs * activation_percentage)

        # Initialize all 4 enhancements
        self.confidence_weighting = ConfidenceWeighting(
            activation_epoch=self.activation_epoch,
            min_weight=0.98,
            max_weight=1.02
        )

        self.temperature_scaling = TemperatureScaling(
            activation_epoch=self.activation_epoch,
            init_temp=1.05,
            fixed=True
        )

        self.class_balancing = SafeClassBalancing(
            activation_epoch=self.activation_epoch,
            update_interval=999  # Never update (one-time activation only)
        )

        self.energy_detection = EnergyBasedDetection(
            activation_epoch=self.activation_epoch,
            energy_threshold=0.5
        )

        # Store all enhancements
        self.enhancements = [
            self.confidence_weighting,
            self.temperature_scaling,
            self.class_balancing,
            self.energy_detection
        ]

        print("=" * 80)
        print("ENHANCEMENT MANAGER INITIALIZED")
        print("=" * 80)
        print(f"Total epochs: {total_epochs}")
        print(f"Activation epoch: {self.activation_epoch} (last {int((1-activation_percentage)*100)}%)")
        print(f"Enhancements registered: {len(self.enhancements)}")
        for enh in self.enhancements:
            print(f"  - {enh.name}")
        print("=" * 80)

    def check_and_activate(self, epoch: int, **kwargs) -> Dict[str, Any]:
        """
        Check which enhancements should activate at this epoch and activate them.

        Args:
            epoch: Current training epoch
            **kwargs: Additional arguments needed by specific enhancements
                - model: torch.nn.Module (for energy detection, class balancing)
                - unlabel_loader: DataLoader (for class balancing)
                - device: torch.device

        Returns:
            Dict of activated enhancements and their return values
        """
        activated = {}

        # Check if we're at the activation epoch
        if epoch == self.activation_epoch:
            print(f"\n{'='*80}")
            print(f"EPOCH {epoch}: ENHANCEMENT ACTIVATION PHASE")
            print(f"{'='*80}")

        # Check each enhancement
        for enhancement in self.enhancements:
            if enhancement.should_activate(epoch):
                # Activate based on enhancement type
                if isinstance(enhancement, ConfidenceWeighting):
                    result = enhancement.activate()
                    activated['confidence_weighting'] = result

                elif isinstance(enhancement, TemperatureScaling):
                    result = enhancement.activate()
                    # Move to device if provided
                    if 'device' in kwargs:
                        result = result.to(kwargs['device'])
                    activated['temperature_scaling'] = result

                elif isinstance(enhancement, SafeClassBalancing):
                    # Need to generate pseudo-labels first
                    if 'model' in kwargs and 'unlabel_loader' in kwargs and 'device' in kwargs:
                        from orca_cifar import get_pseudo_labels  # Import here to avoid circular dependency
                        temp_scaler = activated.get('temperature_scaling', None)
                        pseudo_labels = get_pseudo_labels(
                            kwargs['model'],
                            kwargs['unlabel_loader'],
                            kwargs['device'],
                            temp_scaler
                        )
                        result = enhancement.activate(pseudo_labels=pseudo_labels)
                        activated['class_balancing'] = result

                elif isinstance(enhancement, EnergyBasedDetection):
                    result = enhancement.activate()
                    activated['energy_detection'] = result

        if activated and epoch == self.activation_epoch:
            print(f"{'='*80}\n")

        return activated

    def get_status(self) -> Dict[str, bool]:
        """Get activation status of all enhancements."""
        return {enh.name: enh.is_active for enh in self.enhancements}

    def reset_all(self):
        """Reset all enhancements (useful for testing)."""
        for enh in self.enhancements:
            enh.reset()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_pseudo_labels_with_energy(model, unlabel_loader, device, temp_scaler=None, energy_detector=None):
    """
    Generate pseudo-labels with optional energy-based filtering.

    Args:
        model: Trained model
        unlabel_loader: DataLoader for unlabeled data
        device: torch device
        temp_scaler: Optional temperature scaler
        energy_detector: Optional energy-based detector

    Returns:
        pseudo_labels: Array of predicted labels
        energy_scores: Array of energy scores (if energy_detector provided)
        novel_mask: Boolean array indicating novel classes (if energy_detector provided)
    """
    model.eval()
    if temp_scaler is not None:
        temp_scaler.eval()

    pseudo_labels = []
    energy_scores = [] if energy_detector else None
    novel_mask = [] if energy_detector else None

    with torch.no_grad():
        for batch_idx, ((x, _), _) in enumerate(unlabel_loader):
            x = x.to(device)
            output, _ = model(x)

            # Apply temperature scaling if available
            if temp_scaler is not None:
                prob = temp_scaler(output)
            else:
                prob = F.softmax(output, dim=1)

            # Get predictions
            _, pred = prob.max(1)
            pseudo_labels.extend(pred.cpu().numpy().tolist())

            # Compute energy scores if detector available
            if energy_detector and energy_detector.is_active:
                energy = energy_detector.compute_energy(output)
                mask = energy_detector.get_novel_mask(output)
                energy_scores.extend(energy.cpu().numpy().tolist())
                novel_mask.extend(mask.cpu().numpy().tolist())

    if energy_detector and energy_detector.is_active:
        return np.array(pseudo_labels), np.array(energy_scores), np.array(novel_mask)
    else:
        return np.array(pseudo_labels), None, None
