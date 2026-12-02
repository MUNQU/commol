# Finite differences

[Back to Design decisions](../design-decisions.md)

How `FiniteDifferences` reads an output that its runs do not move on one side
of the point. Its steps and its errors are in
[Sensitivities come from one port](identifiability.md#sensitivities-come-from-one-port).

## An output flat on one side has no slope

An output equal to its value at the point in both runs of one side of a
central difference is flat on that side: its derivative is 0, with the
rounding of those runs as its error (`flat_side`). Runs at different values
give the same number only where the parameter does not reach the output, so
the equality is exact. A one-sided difference reads one side already, and its
difference of equal runs is 0.

Without the rule, an onset of the output within `2h` of the point, such as a
calibrated day before which a mean is 0, gives half the slope of the other
side. At a mean held at 0, the edge of a count model, that slope makes the
information of the Gauss–Newton curvature infinite, although a mean that
cannot go below 0 is at a minimum there and, where differentiable, has no
slope. The error must be 0 as well: the curvature skips an argument only when
its row and the error of its row are 0 (`add_term`). A curvature that is still
not finite names the observation, the parameter and the derivative of the part
on the edge (`not_finite` in `local/curvature.rs`).

| Alternative | Why not |
|---|---|
| The curvature adds nothing for a count of 0 at a mean of 0, whatever its slope | It cannot tell the half slope of an onset from the slope of a mean that its model lets go below 0, whose information is infinite. |
| Steps that do not reach the onset | They cost runs and may not end, as halving the steps of the Hessian ([curvature](curvature.md#the-steps-of-the-hessian-keep-the-objective-a-number)). |
| An equality within the rounding of the runs | Two runs of a smooth output can differ by less than their rounding; only an exact equality says that the parameter does not reach it. |

**Guards:** `crates/commol-inference/tests/test_local.rs::a_mean_held_at_its_edge_on_one_side_of_the_fit_has_no_slope`,
`crates/commol-inference/tests/test_local.rs::a_count_of_zero_at_a_mean_held_at_its_edge_adds_no_curvature`,
`crates/commol-inference/tests/test_local.rs::a_slope_of_zero_with_an_error_at_the_edge_is_named`,
`crates/commol-inference/tests/test_local.rs::a_mean_on_the_edge_names_its_part`,
`crates/commol-inference/tests/test_local.rs::a_mean_on_the_edge_of_its_model_has_no_finite_curvature`.
