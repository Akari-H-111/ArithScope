import Mixed
import Mathlib.Data.ZMod.Basic

open Finset
namespace Profile
noncomputable section

def mult (d n : ℕ) (x : ZMod n) := (d : ZMod n) * x

theorem scale_count (d m : ℕ) [NeZero (d*m)] [Fintype (Set.range (mult d (d*m)))]
    (hd : d ≠ 0) (hm : 0 < m) :
    Fintype.card (Set.range (mult d (d*m))) = m := by
  let f : Fin m → Set.range (mult d (d*m)) :=
    fun i => ⟨mult d (d*m) i.val, i.val, rfl⟩
  have bij : Function.Bijective f := by
    constructor
    · intro i j eq
      have e : (d:ZMod (d*m)) * i.val = (d:ZMod (d*m)) * j.val := congrArg Subtype.val eq
      rw [← Nat.cast_mul, ← Nat.cast_mul, ZMod.natCast_eq_natCast_iff] at e
      have h := Nat.ModEq.mul_left_cancel' hd e
      exact Fin.ext (by simpa [Nat.ModEq, Nat.mod_eq_of_lt i.isLt, Nat.mod_eq_of_lt j.isLt] using h)
    · rintro ⟨_,x,rfl⟩
      refine ⟨⟨x.val % m,Nat.mod_lt _ hm⟩,Subtype.ext ?_⟩
      change (d : ZMod (d*m)) * ↑(x.val % m) = d * x
      have e := Nat.ModEq.mul_left' d (show x.val % m ≡ x.val [MOD m] from Nat.mod_mod _ _)
      have h := (ZMod.natCast_eq_natCast_iff _ _ _).mpr e
      simpa only [Nat.cast_mul, ZMod.natCast_zmod_val] using h
  exact (Fintype.card_congr (Equiv.ofBijective f bij)).symm.trans (Fintype.card_fin _)

theorem count (p s v : ℕ) (hp : 0 < p) [NeZero (p^s)] [Fintype (Set.range (mult (p^v) (p^s)))] :
    Fintype.card (Set.range (mult (p^v) (p^s))) = p^(s-v) := by
  by_cases h : v ≤ s
  · have he : p^s = p^v * p^(s-v) := by rw [mul_comm, Nat.pow_sub_mul_pow _ h]
    have gen (n : ℕ) (hn : n = p^v * p^(s-v)) [NeZero n]
        [Fintype (Set.range (mult (p^v) n))] :
        Fintype.card (Set.range (mult (p^v) n)) = p^(s-v) := by
      subst n
      exact scale_count _ _ (pow_ne_zero _ hp.ne') (pow_pos hp _)
    exact gen _ he
  · have nul : (↑(p^v) : ZMod (p^s)) = 0 :=
      (ZMod.natCast_eq_zero_iff _ _).mpr (pow_dvd_pow p (le_of_not_ge h))
    rw [Nat.sub_eq_zero_of_le (le_of_not_ge h), pow_zero]
    apply Fintype.card_eq_one_iff.mpr
    refine ⟨⟨_,0,rfl⟩, ?_⟩
    rintro ⟨_,x,rfl⟩
    apply Subtype.ext
    simp [mult, nul]

theorem diagonal {I : Type} [Fintype I] (v : I → ℕ) (p s : ℕ) (hp : 0 < p)
    [NeZero (p^s)] [∀ i, Fintype (Set.range (mult (p^(v i)) (p^s)))]
    [Fintype (Set.range (Mixed.block (fun i => mult (p^(v i)) (p^s))))] :
    Fintype.card (Set.range (Mixed.block (fun i => mult (p^(v i)) (p^s)))) = p ^ Mixed.logSize v s := by
  rw [Mixed.image_product (fun i => mult (p^(v i)) (p^s)) (Mixed.block (fun i => mult (p^(v i)) (p^s))) id id (fun _ => rfl) id id
    Function.surjective_id Function.injective_id]
  simp_rw [count p s _ hp]
  exact (Finset.prod_pow_eq_pow_sum _ _ _)

#print axioms diagonal
end
end Profile
