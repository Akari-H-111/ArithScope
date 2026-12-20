import Unified
import Cyclic
namespace Unified
open PrimeStep Finset Digit
noncomputable section
open scoped Classical

variable {I C : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]
variable (m n : ℕ) [Fintype (Sites m n)]
variable (k : C → I → Mode) (on : C → ℕ → Bool)

def filtered (k : I → Mode) (w : Site Y → V (Sites m n)) (x : Site Y) (b : Sites m n) :=
  ∑ y, (∏ i, (kernel (k i) (x i) (y i) : ℤ)) * w y b

def report (q : ℕ) (w : Site Y → V (Sites m n)) :=
  bank m n k on q (fun a => Profile.reduce q (w a))

omit [DecidableEq I] in
theorem cast_kernel (q : ℕ) (mode : Mode) {X : Type} [Fintype X] [DecidableEq X] (x y : X) :
    ((kernel mode x y : ℤ) : ZMod q) = kernel mode x y := by
  cases mode <;> by_cases h : x = y <;> simp [kernel, h]

omit [∀ i, Zero (Y i)] in
theorem evaluation (q : ℕ) (w : Site Y → V (Sites m n)) (x : Site Y) (c : C)
    (t : Sites m n) :
    report m n k on q w x (c,t) =
      Profile.reduce q (transform m (on c) n (filtered m n (k c) w x)) t := by
  unfold report bank stack Profile.reduce
  rw [linearize _ _ (tower_diagonal m (on c) n)]
  unfold filtered
  simp only [Int.cast_sum, Int.cast_mul, Int.cast_prod, cast_kernel, mul_sum, rowsAt]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro y _
  ring

omit [∀ i, Zero (Y i)] in
theorem full_equivalence (q : ℕ) (x y : Site Y → V (Sites m n)) :
    report m n k on q x = report m n k on q y ↔
    ∀ a c, Cyclic.full m (on c) q n (filtered m n (k c) x a) (filtered m n (k c) y a) := by
  constructor
  · intro h a c
    apply (Cyclic.observe_iff _ _ _ _ _ _).mp
    funext t
    rw [← evaluation,← evaluation,h]
  · intro h
    funext a ⟨c,t⟩
    rw [evaluation,evaluation,(Cyclic.observe_iff _ _ _ _ _ _).mpr (h a c)]

theorem full_smith (s : ℕ) [NeZero ((m+2)^s)]
    (cop : (Fintype.card (Site Y)).Coprime ((m+2)^s)) :
    ∃ v : Site Y → Sites m n → ℕ,
    (∀ a i, (weights m (chosen k on a) n i = 0 ∧ v a i = s) ∨
      weights m (chosen k on a) n i = radix m ^ v a i) ∧
    Nat.card (Set.range (report (Y := Y) m n k on ((m+2)^s))) =
      (m+2) ^ ∑ a, Mixed.logSize (v a) s ∧
    ∀ x y : Site Y → V (Sites m n),
      report m n k on ((m+2)^s) x = report m n k on ((m+2)^s) y ↔
      ∀ a c, Cyclic.full m (on c) ((m+2)^s) n
        (filtered m n (k c) x a) (filtered m n (k c) y a) := by
  obtain ⟨v,hv,eq⟩ := smith_unified m n k on s cop
  refine ⟨v,hv,?_,full_equivalence _ _ _ _ _⟩
  let q := (m+2)^s
  let f := fun w : Site Y → V (Sites m n) => fun a => Profile.reduce q (w a)
  have onto : Function.Surjective f := by
    intro z
    exact ⟨fun a i => (z a i).cast, funext fun a => funext fun i => ZMod.intCast_zmod_cast _⟩
  change Nat.card (Set.range (bank m n k on q ∘ f)) = _
  rw [onto.range_comp]
  exact eq

#print axioms full_smith
end
end Unified
