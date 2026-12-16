import ArithmeticSmith

namespace Unified
open PrimeStep Finset Digit
noncomputable section
open scoped Classical
variable {I : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]
variable (m n : ℕ) [Fintype (Sites m n)] (ord : Site Y → ℕ) (levels : ℕ → ℕ → Bool)

def filteredCore (d : ℕ) (w : Site Y → V (Sites m n)) (x : Site Y) (b : Sites m n) :=
  ∑ y, (core ord d x y : ℤ) * w y b

theorem cast_core (q d : ℕ) (x y : Site Y) :
    ((core ord d x y : ℤ) : ZMod q) = core ord d x y := by
  simp [core, P, Q, dec, enc, apply_ite ((↑) : ℤ → ZMod q)]

theorem evalCore (q : ℕ) (w : Site Y → V (Sites m n)) (x : Site Y) (d : ℕ)
    (t : Sites m n) :
    observed m n ord levels q (fun a => Profile.reduce q (w a)) x (d,t) =
      Profile.reduce q (transform m (levels d) n (filteredCore m n ord d w x)) t := by
  unfold observed Profile.reduce
  rw [linearize _ _ (tower_diagonal m (levels d) n)]
  unfold filteredCore
  simp only [matrix,Int.cast_sum, Int.cast_mul, cast_core, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro y _
  ring

theorem all_rows (q : ℕ) (x y : Site Y → V (Sites m n)) :
    observed m n ord levels q (fun a => Profile.reduce q (x a)) =
    observed m n ord levels q (fun a => Profile.reduce q (y a)) ↔
    ∀ a d, Cyclic.full m (levels d) q n (filteredCore m n ord d x a) (filteredCore m n ord d y a) := by
  constructor
  · intro h a d
    apply (Cyclic.observe_iff _ _ _ _ _ _).mp
    funext t
    rw [← evalCore,← evalCore,h]
  · intro h
    funext a ⟨d,t⟩
    rw [evalCore,evalCore,(Cyclic.observe_iff _ _ _ _ _ _).mpr (h a d)]

#print axioms all_rows
end
end Unified
