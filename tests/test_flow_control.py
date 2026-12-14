from plant_pheno.config import TrainingParams
from plant_pheno.train.flow_control import ClassesObjectiveState, TrainingState


def _make_training_state(stopping_patience: int = 3) -> TrainingState:
    params = TrainingParams(
        epochs=10,
        stopping_patience=stopping_patience,
        unfreeze=False,
        unfreezing_patience=3,
        unfreezing_cooldown=3,
        starting_block=0,
        max_stages=3,
        block_per_stage=1,
        best_objective=0.0,
    )
    return TrainingState(
        classes_states=ClassesObjectiveState(class_count=3),
        training_params=params,
    )


def test_stop_condition_triggers_when_pr_auc_macro_decreases_even_if_class_improves():
    state = _make_training_state(stopping_patience=3)

    # Epoch 0: initial metrics
    state.patience_counter([0.50, 0.50, 0.50], pr_auc_macro=0.60)
    assert not state.stop_condition()
    assert not state.pr_auc_macro_decreased

    # Epoch 1: pr_auc_macro improves
    state.patience_counter([0.55, 0.50, 0.50], pr_auc_macro=0.65)
    assert not state.stop_condition()
    assert not state.pr_auc_macro_decreased

    # Epoch 2: equal pr_auc_macro does not trigger stop
    state.patience_counter([0.60, 0.50, 0.50], pr_auc_macro=0.65)
    assert not state.stop_condition()
    assert not state.pr_auc_macro_decreased

    # Epoch 3: class 0 still improves (staleness[0] == 0), but pr_auc_macro drops
    state.patience_counter([0.70, 0.45, 0.45], pr_auc_macro=0.63)
    assert state.classes_states.staleness[0] == 0
    assert state.pr_auc_macro_decreased is True
    assert state.prev_pr_auc_macro == 0.65
    assert state.curr_pr_auc_macro == 0.63
    assert state.stop_condition() is True


def test_stop_condition_falls_back_to_patience_without_pr_auc_macro():
    state = _make_training_state(stopping_patience=2)

    state.patience_counter([0.50, 0.50, 0.50])
    assert not state.stop_condition()

    state.patience_counter([0.50, 0.50, 0.50])
    assert not state.stop_condition()

    state.patience_counter([0.50, 0.50, 0.50])
    assert state.stop_condition() is True
