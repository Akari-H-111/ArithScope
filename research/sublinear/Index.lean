import Complete

namespace Unified
open PrimeStep Cyclic Finset
noncomputable section

@[instance_reducible] def enumeration (m : ℕ) : (n : ℕ) → Fintype (Sites m n)
  | 0 => inferInstanceAs (Fintype Unit)
  | n+1 =>
    let _ := enumeration m n
    inferInstanceAs (Fintype (Sites m n × D (Fin m)))

theorem size (m n : ℕ) : @Fintype.card (Sites m n) (enumeration m n) = (m+2)^n := by
  induction n with
  | zero => exact Fintype.card_unit
  | succ n ih =>
    let _ := enumeration m n
    change Fintype.card (Sites m n × D (Fin m)) = _
    rw [Fintype.card_prod, ih, pow_succ]
    simp [D, Fintype.card_option]

def coord (m n : ℕ) : Sites m n ≃ Fin ((m+2)^n) :=
  let _ := enumeration m n
  Equiv.ofBijective (fun i => (⟨idx m n i, idx_lt n i⟩ : Fin ((m+2)^n)))
    ((Fintype.bijective_iff_injective_and_card _).mpr
      ⟨fun _ _ h => idx_injective n (congrArg Fin.val h), by rw [Fintype.card_fin]; exact size m n⟩)

theorem residue_mass (m n : ℕ) (x : V (Sites m n × D (Fin m))) (i : Sites m n) :
    let _ := enumeration m n
    mass x i = ∑ a : Sites m n × D (Fin m),
      if idx m (n+1) a % (m+2)^n = idx m n i then x a else 0 := by
  classical
  intro
  rw [Fintype.sum_prod_type]
  have h (a : Sites m n × D (Fin m)) : idx m (n+1) a % (m+2)^n = idx m n i ↔ a.1 = i := under_iff n i a
  simp_rw [h]
  rw [sum_comm]
  simp [mass]

#print axioms coord
#print axioms residue_mass

end
end Unified
