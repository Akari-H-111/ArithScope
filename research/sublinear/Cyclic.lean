import TowerImage
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.LinearCombination

/-!
# The tower keeps every full child contrast

The recursive prime-power tower `PrimeStep.transform m on n` acts on integer inputs over
`Sites m n`. Each node has `m + 2` children (`D (Fin m)`), and the radix is `p = m + 2`.
At a node `i` with input `x`, the grouped mass is `∑ c, x (i,c)`. The full child contrast
of child `c` is `p * x (i,c) - mass`. This is defined for all `m + 2` children, including
the child `none`, which the transform does not store (its contrast is redundant).

`observe_iff` says: two integer inputs give the same transform modulo `N` exactly when all
their full contrasts, each scaled by its level weight `p ^ n`, agree modulo `N` at every
included level. The scaling matters: when `gcd(p, N) > 1`, the unscaled contrasts need not
agree. The modulus is named `N` because `n` is the depth, as in `Tower.lean`. `full_of_dvd` says that
agreement modulo `N'` implies agreement modulo every divisor `N` of `N'`. `full_zero_iff`
is the characteristic-zero case (`ZMod 0 = ℤ`): there `full` is equality of the transform.
-/

namespace Cyclic
open PrimeStep Finset

variable {m n : ℕ}

/-- The grouped mass of each node: the sum over its `m + 2` children. -/
def mass (x : V (Sites m n × D (Fin m))) : V (Sites m n) :=
  fun i => ∑ c : D (Fin m), x (i,c)

/-- The full child contrast `p * x (i,c) - mass`, for every child `c`, including `none`. -/
def contrast (x : V (Sites m n × D (Fin m))) (i : Sites m n) (c : D (Fin m)) : ℤ :=
  radix m * x (i,c) - mass x i

theorem contrast_sum (x : V (Sites m n × D (Fin m))) (i : Sites m n) :
    ∑ c, contrast x i c = 0 := by
  unfold contrast
  rw [sum_sub_distrib, ← mul_sum, sum_const, card_univ]
  simp only [Fintype.card_option, Fintype.card_fin, nsmul_eq_mul, mass, radix]
  push_cast
  ring

theorem scaled_none (x : V (Sites m n × D (Fin m))) (i : Sites m n) (a : ℤ) :
    a * contrast x i none = -∑ c : Option (Fin m), a * contrast x i (some c) := by
  have h := contrast_sum x i
  rw [Fintype.sum_option] at h
  rw [← mul_sum]
  linear_combination a * h

theorem transform_none (on : ℕ → Bool) (x : V (Sites m (n+1))) (i : Sites m n) :
    transform m on (n+1) x (i,none) = transform m on n (mass (n := n) x) i := rfl

theorem capture_child (on : ℕ → Bool) (x : V (Sites m (n+1))) (i : Sites m n)
    (c : Option (Fin m)) :
    transform m on (n+1) x (i,some c) = level m on n * contrast (n := n) x i (some c) := by
  show step (J := Fin m) (I := Sites m n) (radix m) (level m on n) (transform m on n) x
    (i,some c) = _
  rw [child (I := Sites m n) (J := Fin m) _ _ _ x]
  simp only [contrast, mass]
  ring

/-- The redundant child is captured: its scaled contrast is minus the sum of the stored ones. -/
theorem capture_redundant (on : ℕ → Bool) (x : V (Sites m (n+1))) (i : Sites m n) :
    level m on n * contrast (n := n) x i none =
      -∑ c : Option (Fin m), transform m on (n+1) x (i,some c) := by
  rw [scaled_none (n := n) x i]
  simp only [capture_child]

/-- At every included level, the full contrasts scaled by the level weight `radix m ^ n`
agree modulo `N`; at level 0 the root masses agree. Recursion on the grouped masses. -/
def full (m : ℕ) (on : ℕ → Bool) (N : ℕ) : (n : ℕ) → V (Sites m n) → V (Sites m n) → Prop
  | 0 => fun x y => on 0 = true → ((x () : ℤ) : ZMod N) = ((y () : ℤ) : ZMod N)
  | n+1 => fun x y => full m on N n (mass (n := n) x) (mass (n := n) y) ∧
      (on (n+1) = true → ∀ (i : Sites m n) (c : D (Fin m)),
        ((radix m ^ n * contrast (n := n) x i c : ℤ) : ZMod N) =
          ((radix m ^ n * contrast (n := n) y i c : ℤ) : ZMod N))

theorem observe_iff (m : ℕ) (on : ℕ → Bool) (N n : ℕ) (x y : V (Sites m n)) :
    Profile.reduce N (transform m on n x) = Profile.reduce N (transform m on n y) ↔
      full m on N n x y := by
  induction n with
  | zero =>
    show _ ↔ (on 0 = true → _)
    constructor
    · intro h h0
      have e := congrFun h ()
      simpa [Profile.reduce, transform, h0] using e
    · intro h
      funext i
      change Unit at i
      cases i
      cases hb : on 0
      · simp [Profile.reduce, transform, hb]
      · simp [Profile.reduce, transform, hb, h hb]
  | succ n ih =>
    show _ ↔ full m on N n (mass (n := n) x) (mass (n := n) y) ∧ _
    rw [← ih]
    constructor
    · intro h
      have hc (i : Sites m n) (c : Option (Fin m)) :
          ((level m on n * contrast (n := n) x i (some c) : ℤ) : ZMod N) =
            ((level m on n * contrast (n := n) y i (some c) : ℤ) : ZMod N) := by
        have e := congrFun h (i,some c)
        simp only [Profile.reduce] at e
        rwa [capture_child, capture_child] at e
      refine ⟨?_, ?_⟩
      · funext i
        have e := congrFun h (i,none)
        simp only [Profile.reduce] at e ⊢
        rwa [transform_none, transform_none] at e
      · intro hon i c
        have hl : level m on n = radix m ^ n := by simp [level, hon]
        rw [← hl]
        cases c with
        | some c => exact hc i c
        | none =>
          rw [scaled_none (n := n) x i, scaled_none (n := n) y i]
          simp only [Int.cast_neg, Int.cast_sum, hc]
    · rintro ⟨h0, h1⟩
      funext a
      change Sites m n × D (Fin m) at a
      rcases a with ⟨i, _ | c⟩
      · simp only [Profile.reduce]
        rw [transform_none, transform_none]
        exact congrFun h0 i
      · simp only [Profile.reduce]
        rw [capture_child, capture_child]
        cases hon : on (n+1)
        · simp [level, hon]
        · have e := h1 hon i (some c)
          simpa [level, hon] using e

/-- Agreement modulo `N'` gives agreement modulo every divisor `N` of `N'`. -/
theorem full_of_dvd (on : ℕ → Bool) {N N' : ℕ} (hd : N ∣ N') (x y : V (Sites m n))
    (h : full m on N' n x y) : full m on N n x y := by
  rw [← observe_iff] at h ⊢
  funext i
  have e := congrFun h i
  simp only [Profile.reduce] at e ⊢
  rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at e ⊢
  exact (Int.natCast_dvd_natCast.mpr hd).trans e

/-- Characteristic zero: `full` modulo `0` is equality of the integer transform. -/
theorem full_zero_iff (on : ℕ → Bool) (x y : V (Sites m n)) :
    full m on 0 n x y ↔ transform m on n x = transform m on n y := by
  rw [← observe_iff]
  constructor
  · intro h
    funext i
    have e := congrFun h i
    simpa [Profile.reduce] using e
  · intro h
    rw [h]

/-! ## Natural indexing by base-`p` digits -/

/-- The base-`p` digit of a child: `some (some j) ↦ j`, `some none ↦ m`, and the
redundant child `none ↦ m + 1` (the last digit). -/
def digit : D (Fin m) → ℕ
  | some (some j) => j.val
  | some none => m
  | none => m + 1

theorem digit_lt (c : D (Fin m)) : digit c < m + 2 := by
  rcases c with _ | _ | j
  · simp [digit]
  · simp [digit]
  · have := j.isLt
    simp only [digit]
    omega

theorem digit_injective : Function.Injective (digit (m := m)) := by
  intro c d h
  rcases c with _ | _ | ⟨j, hj⟩ <;> rcases d with _ | _ | ⟨k, hk⟩ <;>
    simp only [digit] at h <;> first | rfl | omega | (subst h; rfl)

/-- The natural index of a site: digit `n` (place value `p ^ n`) is the child at depth `n+1`. -/
def idx (m : ℕ) : (n : ℕ) → Sites m n → ℕ
  | 0 => fun _ => 0
  | n+1 => fun a => idx m n a.1 + (m+2)^n * digit a.2

theorem idx_lt (n : ℕ) (i : Sites m n) : idx m n i < (m+2)^n := by
  induction n with
  | zero => simp [idx]
  | succ n ih =>
    change Sites m n × D (Fin m) at i
    rcases i with ⟨i, c⟩
    have h1 := ih i
    have h2 : digit c + 1 ≤ m + 2 := digit_lt c
    show idx m n i + (m+2)^n * digit c < (m+2)^(n+1)
    calc idx m n i + (m+2)^n * digit c < (m+2)^n + (m+2)^n * digit c := by omega
      _ = (m+2)^n * (digit c + 1) := by ring
      _ ≤ (m+2)^n * (m+2) := Nat.mul_le_mul_left _ h2
      _ = (m+2)^(n+1) := (pow_succ _ _).symm

/-- The residue mod `p ^ n` of a child's index is its parent's index. -/
theorem idx_mod (n : ℕ) (i : Sites m n) (c : D (Fin m)) :
    idx m (n+1) (i,c) % (m+2)^n = idx m n i := by
  show (idx m n i + (m+2)^n * digit c) % (m+2)^n = idx m n i
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (idx_lt n i)]

/-- The quotient by `p ^ n` of a child's index is the child's digit. -/
theorem idx_div (n : ℕ) (i : Sites m n) (c : D (Fin m)) :
    idx m (n+1) (i,c) / (m+2)^n = digit c := by
  show (idx m n i + (m+2)^n * digit c) / (m+2)^n = digit c
  rw [Nat.add_mul_div_left _ _ (pow_pos (by omega : 0 < m + 2) n), Nat.div_eq_of_lt (idx_lt n i), zero_add]

theorem idx_injective (n : ℕ) : Function.Injective (idx m n) := by
  induction n with
  | zero => intro a b _; rfl
  | succ n ih =>
    intro a b h
    change Sites m n × D (Fin m) at a b
    rcases a with ⟨i, c⟩
    rcases b with ⟨j, d⟩
    have hi : i = j := ih (by rw [← idx_mod n i c, ← idx_mod n j d, h])
    have hc : c = d := digit_injective (by rw [← idx_div n i c, ← idx_div n j d, h])
    rw [hi, hc]

/-- A site of depth `n+1` lies under node `i` exactly when its index is `≡ idx i (mod p ^ n)`.
So `mass x i` sums `x` over one residue class mod `p ^ n`, and `full` recurses over nested
residue classes. -/
theorem under_iff (n : ℕ) (i : Sites m n) (a : Sites m (n+1)) :
    idx m (n+1) a % (m+2)^n = idx m n i ↔ a.1 = i := by
  change Sites m n × D (Fin m) at a
  rcases a with ⟨j, c⟩
  rw [idx_mod]
  exact (idx_injective n).eq_iff

#print axioms digit_injective
#print axioms idx_lt
#print axioms idx_mod
#print axioms idx_div
#print axioms idx_injective
#print axioms under_iff
#print axioms contrast_sum
#print axioms scaled_none
#print axioms transform_none
#print axioms capture_child
#print axioms capture_redundant
#print axioms observe_iff
#print axioms full_of_dvd
#print axioms full_zero_iff

end Cyclic
