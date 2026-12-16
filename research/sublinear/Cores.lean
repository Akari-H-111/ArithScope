import Smith

open Finset Digit PrimeStep
namespace Unified
noncomputable section
open scoped Classical
variable {I : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]
variable {R : Type} [CommRing R]

def core (order : Site Y → ℕ) (d : ℕ) (x y : Site Y) : R :=
  ∑ a, if order a = d then P x a * Q a y else 0

variable (m n : ℕ) [Fintype (Sites m n)] (ord : Site Y → ℕ) (levels : ℕ → ℕ → Bool)

def observed (q : ℕ) (v : Site Y → Sites m n → ZMod q) (x : Site Y) (r : ℕ × Sites m n) :=
  let d := r.1
  let i := r.2
  ∑ y, (core ord d x y : ZMod q) * matrix (transform m (levels d) n) q (v y) i

def pieces (q : ℕ) (a : Site Y) (v : Sites m n → ZMod q) (r : ℕ × Sites m n) :=
  let d := r.1
  let i := r.2
  if ord a = d then matrix (transform m (levels d) n) q v i else 0

omit [Fintype I] [DecidableEq I] [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)] in
theorem piece_size (q : ℕ) (a : Site Y) :
    Nat.card (Set.range (pieces m n ord levels q a)) =
      Nat.card (Set.range (Profile.reduce q ∘ transform m (levels (ord a)) n)) := by
  rw [← matrix_image _ _ (tower_diagonal _ _ _)]
  apply same_range_size
  intro x y
  constructor
  · intro h
    funext i
    simpa [pieces] using congrFun h (ord a,i)
  · intro h
    funext ⟨d,i⟩
    by_cases hd : ord a = d
    · subst d; simp [pieces,h]
    · simp [pieces,hd]

theorem core_factor (q : ℕ) (v : Site Y → Sites m n → ZMod q) :
    observed m n ord levels q v = mix P (Mixed.block (pieces m n ord levels q) (mix Q v)) := by
  funext x ⟨d,i⟩
  unfold observed core mix
  dsimp only
  simp_rw [sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro a _
  by_cases h : ord a = d
  · simp only [h, if_true, Mixed.block, pieces, matrix]
    simp_rw [mul_sum]
    rw [sum_comm]
    apply sum_congr rfl
    intro j _
    apply sum_congr rfl
    intro y _
    ring
  · simp [h, Mixed.block, pieces]

theorem core_product (q : ℕ) [NeZero q] (cop : (Fintype.card (Site Y)).Coprime q) :
    Nat.card (Set.range (observed m n ord levels q)) =
      ∏ a, Nat.card (Set.range (Profile.reduce q ∘ transform m (levels (ord a)) n)) := by
  classical
  obtain ⟨u, hu⟩ := (ZMod.isUnit_iff_coprime _ _).mpr cop
  have ha : (Fintype.card (Site Y) : ZMod q) * (↑u⁻¹) = 1 := by rw [←hu]; exact u.mul_inv
  let f := pieces m n ord levels q
  let : Fintype (Set.range (observed m n ord levels q)) := Fintype.ofFinite _
  let : ∀ a, Fintype (Set.range (f a)) := fun _ => Fintype.ofFinite _
  have e : Fintype.card (Set.range (observed m n ord levels q)) =
      ∏ a, Fintype.card (Set.range (f a)) := by
    apply Mixed.image_product f _ (mix Q) (mix P) (core_factor m n ord levels q)
      (fun x => mix P (fun i b => (↑u⁻¹ : ZMod q) * x i b)) (mix Q)
    · intro z
      refine ⟨z, ?_⟩
      funext i b
      simp only [Function.comp_apply, inverse, ← mul_assoc, ha, one_mul]
    · intro x y h
      funext i b
      have eq := congrFun (congrFun h i) b
      simp only [Function.comp_apply, inverse] at eq
      exact (ZMod.isUnit_iff_coprime _ _ |>.mpr cop).mul_left_cancel eq
  rw [Nat.card_eq_fintype_card,e]
  apply prod_congr rfl
  intro a _
  exact Nat.card_eq_fintype_card.symm.trans (piece_size _ _ _ _ _ a)

theorem grouped (q N : ℕ) [NeZero q] (hn : N ≠ 0) (cop : (Fintype.card (Site Y)).Coprime q)
    (div : ∀ a, ord a ∣ N)
    (count : ∀ d ∈ N.divisors, (univ.filter fun a => ord a ∣ d).card = d) :
    Nat.card (Set.range (observed m n ord levels q)) =
    ∏ d ∈ N.divisors, Nat.card (Set.range (Profile.reduce q ∘ transform m (levels d) n)) ^ d.totient := by
  have pos (d) (h : d ∈ N.divisors) := Nat.pos_of_dvd_of_pos (Nat.mem_divisors.mp h).1 (Nat.pos_of_ne_zero hn)
  have closed : ∀ d ∈ N.divisors, ∀ k, k ∣ d → k ∈ N.divisors := fun _ hd _ hk =>
    Nat.mem_divisors.mpr ⟨dvd_trans hk (Nat.mem_divisors.mp hd).1,hn⟩
  rw [core_product _ _ _ _ _ cop]
  have mem : ∀ a ∈ univ, ord a ∈ N.divisors := fun a _ => Nat.mem_divisors.mpr ⟨div a,hn⟩
  rw [← prod_fiberwise_of_maps_to mem]
  apply prod_congr rfl
  intro d hd
  rw [← Grid.totient_fibres _ pos closed ord count d hd, ← prod_const]
  apply prod_congr rfl
  intro a ha
  rw [(mem_filter.mp ha).2]

#print axioms grouped
end
end Unified
